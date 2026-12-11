"""Reproduce four paperlab baskets and apply the registered one-slot retest."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass, field
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

CANDS = Path(__file__).resolve().parent.parent
ROOT = CANDS.parents[4]
sys.path.insert(0, str(ROOT))

from gbrc import manifest
from paperlab import config, data, engine, tools
from paperlab.strategies.lottery_low_max import eligible
from paperlab.strategies.twin_residual_momentum import month_stat

YEAR = pd.Timestamp("2026-01-01")
JULY = pd.Timestamp("2026-07-01")
OCTOBER = pd.Timestamp("2026-10-01")
TRAIN_CUT = pd.Timestamp("2026-09-30")
TOL = 1e-12
CACHE_DAY = "2026-12-10"
AVAILABLE_THROUGH = "2026-12-10"
FRACTIONS = (0.05, 0.08, 0.10, 0.12, 0.15)

KST = {
    "eligible": True,
    "note": (
        "미국 종목·VIX 종가와 전월 자료는 다음 정규장 시가 전에 확인할 수 있다. "
        "서머타임 22:30 KST, 표준시 23:30 KST로 08:00~24:00 주문 시간 안이다. "
        "시가로 평가했으며 지정가의 실제 체결 가격은 다를 수 있다."
    ),
}

COMMON_NOTES = [
    "2026-12-04 명단으로 진행해 편출·상장폐지 생존편향이 있다. 2025년 가격은 지표 준비에만 사용했다.",
    "2026-12-10 이름의 원본 캐시는 12/08 미국장으로 끝난다. 바구니 엔진은 12/07 시가→12/08 시가까지 집계하고, 한 자리 평가는 12/08 종가까지 보유를 평가한다.",
    "본값 및 순위는 실제 청산된 거래 복리다. 분기·월은 청산일에 거래를 귀속하고, 보유 기간 시가·종가 평가는 별도로 남겼다.",
    "평가 시작에 현금으로 시작하고, 평가 첫 시가에 직전 세션의 진입 신호를 반영할 수 있다. 자료 끝이나 분기 경계에서 강제 청산하지 않는다.",
    "선정 후 다음 시가가 결측이면 진입을 건너뛴다. 청산 시가 결측은 다음 유효 시가까지 기다린다. 확인되지 않은 장중 가격은 사용하지 않는다.",
]

@dataclass(frozen=True)
class Candidate:
    slug: str
    rule: str
    extra: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def id(self):
        return "paper-" + self.slug.replace("_", "-")


CANDIDATES = (
    Candidate(
        "kim_vix_rsi_reversion",
        "직전 VIX 창의 분위수 이상인 날, 진입 문턱 미만 중 Wilder RSI가 가장 낮은 종목 한 곳. "
        "RSI 청산 문턱 이상·위기 종료·RSI 결측 시 다음 시가 청산.",
        ("^VIX",),
    ),
    Candidate(
        "kim_vix_bollinger_reversion",
        "직전 VIX 창의 분위수 이상인 날, 모집단 표준편차 밴드 하단을 벗어난 종목 중 "
        "표준편차 단위로 중심선에서 가장 먼 종목 한 곳. 중심선·위기 종료·밴드 결측 시 다음 시가 청산.",
        ("^VIX",),
    ),
    Candidate(
        "lottery_low_max",
        "월 첫 거래일 종가에 전월 최대 일수익이 가장 낮은 편입 나스닥 종목 한 곳을 골라 "
        "다음 시가 체결. 다음 월 첫 거래일에 청산 신호를 내고 다음 시가 청산.",
        notes=(
            "나스닥 여부는 전년도 12/20까지의 SEC 자료를 고정했다. 설계도의 5bp 문구는 12/10 비용 변경 전 문구이고, 비교에 쓴 실제 결과는 비용 0%다.",
            "동시 교체 신호를 건너뛰는 한 자리 규칙에서는 비중 설정 5개가 같은 최저 MAX 종목을 낼 수 있다.",
        ),
    ),
    Candidate(
        "twin_low_ivol",
        "월 첫 거래일 종가에 전월 SPY 회귀 잔차의 표본 표준편차가 가장 낮은 종목 한 곳을 골라 "
        "다음 시가 체결. 다음 월 첫 거래일에 청산 신호를 내고 다음 시가 청산.",
        ("SPY",),
        ("전월 동시 유효 수익률 최소 관측 수와 IVOL 12자리 반올림을 적용했다. 설계도의 5bp 문구는 12/10 비용 변경 전 문구다.",),
    ),
)


def replica_panel(candidate, folder):
    """Read the exact date-keyed cache used by evaluate.run."""
    primary = config.named_universe("sp500")
    union = sorted(set(primary + config.named_universe("us_ai")))
    names = sorted(set(union) | set(candidate.extra))
    key = hashlib.sha1(",".join(names).encode()).hexdigest()[:12]
    cache = config.CACHE / f"panel_{key}_{CACHE_DAY}"
    files = [cache / f"{name}.csv" for name in ("open", "close")]
    inputs = files + [
        ROOT / "paperlab/universes/sp500.txt",
        ROOT / "watchlist.py",
        config.SPECS / f"{candidate.slug}.yaml",
        config.RESULTS / f"{candidate.slug}.json",
        config.REPORTS / f"{CACHE_DAY}.md",
    ]
    if candidate.slug == "lottery_low_max":
        inputs.append(config.CACHE / "edgar_industry/filing_classes_2024_2025_v1.csv")
    manifest_path = folder / "inputs_manifest.json"
    if manifest_path.exists():
        pinned = manifest.verify(manifest_path)
        if {row["path"] for row in pinned["files"]} != {relative(path) for path in inputs}:
            raise manifest.ManifestMismatch("재시험 입력 경로가 고정 목록과 다릅니다.")
    else:
        pinned = manifest.write(
            manifest_path, inputs,
            provider="paperlab 2026-12-10 보존 Yahoo Finance 조정 일봉·유니버스·재현 근거",
            fetched_at=CACHE_DAY,
        )
    fields = {
        path.stem: pd.read_csv(path, index_col=0, parse_dates=True).loc["2025-01-01":AVAILABLE_THROUGH]
        for path in files
    }
    panel = data.Panel(data.stock_sessions(fields, union), primary)
    return panel, pinned


def relative(path):
    return path.relative_to(ROOT).as_posix()


def load_baseline(candidate, panel, module):
    reference_path = config.RESULTS / f"{candidate.slug}.json"
    recorded = json.loads(reference_path.read_text(encoding="utf-8"))
    if recorded["params"] != module.PARAMS:
        raise ValueError(f"{candidate.id}: 원본 결과와 전략 기본값이 다릅니다.")
    weights = module.signal(panel, module.PARAMS)
    sim = engine.simulate(panel, weights, cost_per_side=recorded["cost_main"])
    actual = engine.summarize(sim, engine.benchmark(panel, "equal_weight"))
    differences = []
    comparison = {}
    for key in ("full", "h1", "h2", "q3", "q4"):
        expected = recorded["base"][key]
        measured = actual[key]
        comparison[key] = {"recorded": expected, "reproduced": measured}
        for metric in ("strategy", "mdd", "benchmark", "days"):
            gap = measured[metric] - expected[metric]
            if abs(gap) > TOL:
                differences.append({"window": key, "metric": metric, "difference": gap})
    if actual["activity"]["trade_days"] != recorded["base"]["activity"]["trade_days"]:
        differences.append({
            "metric": "trade_days",
            "difference": actual["activity"]["trade_days"] - recorded["base"]["activity"]["trade_days"],
        })
    last = str(sim.index[-1].date())
    if last != recorded["last_day"]:
        differences.append({"metric": "last_day", "recorded": recorded["last_day"], "reproduced": last})
    return weights, {
        "source": relative(reference_path), "last_return_label": last,
        "cost_per_side": recorded["cost_main"],
        "verdict": recorded["verdict"], "reason": recorded["reason"],
        "rebalance_days": actual["activity"]["trade_days"],
        "matching": not differences, "differences": differences, "windows": comparison,
    }


def settings(candidate, baseline):
    if candidate.slug == "kim_vix_rsi_reversion":
        variants = [
            {**baseline, "period": n, "entry": enter, "exit": close}
            for n, enter, close in product((10, 14, 19), (24, 30, 36), (45, 50, 55))
        ]
    elif candidate.slug == "kim_vix_bollinger_reversion":
        variants = [
            {**baseline, "period": n, "width": width}
            for n, width in product((15, 20, 25), (1.5, 2.0, 2.5))
        ]
    elif candidate.slug == "lottery_low_max":
        return [{"fraction": q} for q in FRACTIONS]
    else:
        return [
            {"fraction": q, "min_days": n} for q, n in product(FRACTIONS, (12, 15, 18))
        ]
    for axis, options in (("vix_days", (105, 147)), ("quantile", (0.75, 0.85))):
        variants.extend({**baseline, axis: value} for value in options)
    return variants


@dataclass
class Signal:
    choice: np.ndarray
    exit: np.ndarray


def best_positive(scores, eligible_mask):
    ranks = np.where(eligible_mask, scores, -np.inf)
    return np.where(eligible_mask.any(axis=1), ranks.argmax(axis=1), -1)


def daily_signal(panel, module, params):
    close = panel.close[panel.tradable]
    crisis = tools.vix_regime(
        panel.close["^VIX"], params["vix_days"], params["quantile"], crisis=True,
    ).to_numpy()[:, None]
    if "entry" in params:
        rsi = module._wilder_rsi(close, params["period"]).to_numpy()
        valid = np.isfinite(rsi) & crisis
        exit_ = ~valid | (rsi >= params["exit"])
        return Signal(best_positive(-rsi, valid & (rsi < params["entry"]) & ~exit_), exit_)
    window = close.rolling(params["period"])
    center = window.mean().to_numpy()
    deviation = window.std(ddof=0).to_numpy()
    prices = close.to_numpy()
    lower = center - params["width"] * deviation
    valid = np.isfinite(lower) & crisis
    exit_ = ~valid | (prices >= center)
    score = np.divide(
        center - prices, deviation, out=np.full_like(prices, np.nan), where=deviation > 0,
    )
    return Signal(best_positive(score, valid & (prices < lower) & ~exit_), exit_)


def monthly_signal(candidate, panel, params):
    close = panel.close[panel.tradable]
    returns = close.pct_change(fill_method=None).to_numpy()
    max_signal = candidate.slug == "lottery_low_max"
    market = None if max_signal else panel.close["SPY"].pct_change(fill_method=None).to_numpy()
    decisions = tools.month_start(panel.dates)
    starts = np.flatnonzero(decisions)
    choices = np.full(len(close), -1, dtype=int)
    for first, day in zip(starts[:-1], starts[1:]):
        valid = np.isfinite(close.iloc[day].to_numpy())
        if max_signal:
            block = returns[first:day]
            valid &= np.isfinite(block).any(axis=0)
            valid &= [eligible(panel.dates[day].year, symbol, False) for symbol in panel.tradable]
            score = -np.max(np.where(np.isfinite(block), block, -np.inf), axis=0)
        else:
            score = -month_stat(returns[first:day], market[first:day], params["min_days"], False).round(12)
        score = np.where(valid, score, np.nan)
        basket = tools.rank_fraction(score, params["fraction"])
        if basket.any():
            choices[day] = int(np.argmax(np.where(basket > 0, score, -np.inf)))
    exits = np.broadcast_to(decisions[:, None], close.shape)
    return Signal(choices, exits)


@dataclass(frozen=True)
class Entry:
    config_idx: int
    symbol_idx: int
    signal_day: pd.Timestamp
    day: pd.Timestamp
    price: float


@dataclass(frozen=True)
class Trade:
    entry: Entry
    exit_signal_day: pd.Timestamp
    exit_day: pd.Timestamp
    exit_price: float

    @property
    def ret(self):
        return self.exit_price / self.entry.price - 1


@dataclass
class PathResult:
    trades: list[Trade] = field(default_factory=list)
    marks: list[tuple] = field(default_factory=list)
    open_entry: Entry | None = None
    pending_exit: pd.Timestamp | None = None
    skipped_entries: int = 0
    delayed_exits: int = 0


class Account:
    def __init__(self, panel, signals):
        self.dates = panel.dates
        self.open = panel.open.reindex(columns=panel.tradable).to_numpy()
        self.close = panel.close[panel.tradable].to_numpy()
        self.signals = signals
        self.last = self.dates[-1] + pd.Timedelta(days=1)

    def run(self, start, config_idx=None, stop=None, schedule=None):
        path = PathResult()
        start_idx = max(1, self.dates.searchsorted(start))
        stop_idx = self.dates.searchsorted(self.last if stop is None else stop)
        equity = 1.0
        mark = equity
        holding = None
        exit_signal = None
        for day in range(start_idx, stop_idx):
            today, yesterday = self.dates[day], self.dates[day - 1]
            previous_mark = mark
            open_mark = mark
            if holding is None:
                chosen = config_idx if schedule is None else schedule.get(today.to_period("M"))
                if chosen is not None:
                    symbol = self.signals[chosen].choice[day - 1]
                    if symbol >= 0:
                        fill = self.open[day, symbol]
                        if np.isfinite(fill) and fill > 0:
                            holding = Entry(chosen, int(symbol), yesterday, today, float(fill))
                        else:
                            path.skipped_entries += 1
            else:
                signal = self.signals[holding.config_idx]
                if exit_signal is None and signal.exit[day - 1, holding.symbol_idx]:
                    exit_signal = yesterday
                fill = self.open[day, holding.symbol_idx]
                tradable = np.isfinite(fill) and fill > 0
                if tradable:
                    open_mark = equity * fill / holding.price
                    if exit_signal is not None:
                        trade = Trade(holding, exit_signal, today, float(fill))
                        path.trades.append(trade)
                        equity *= 1 + trade.ret
                        holding = exit_signal = None
                elif exit_signal is not None:
                    path.delayed_exits += 1
            if holding is None:
                mark = equity
            else:
                close = self.close[day, holding.symbol_idx]
                mark = equity * close / holding.price if np.isfinite(close) and close > 0 else open_mark
            path.marks.append((today, previous_mark, open_mark, mark))
        path.open_entry = holding
        path.pending_exit = exit_signal
        return path


def compound(values):
    return float(np.prod(1 + np.asarray(values, dtype=float)) - 1)


def drawdown(nav):
    nav = np.asarray(nav, dtype=float)
    return float(min(0.0, np.min(nav / np.maximum.accumulate(nav) - 1)))


def trades_in(path, start, stop):
    return [trade for trade in path.trades if start <= trade.exit_day < stop]


def metrics(path, start, stop):
    trades = trades_in(path, start, stop)
    returns = np.asarray([trade.ret for trade in trades])
    marks = [mark for mark in path.marks if start <= mark[0] < stop]
    closed = compound(returns)
    mdd = drawdown(np.r_[1.0, np.cumprod(1 + returns)])
    start_nav = marks[0][1] if marks else 1.0
    nav_open_close = [start_nav]
    for _, _, opened, closed_nav in marks:
        nav_open_close.extend((opened, closed_nav))
    return {
        "trades": len(trades),
        "cum": closed,
        "mdd": mdd,
        "cum_marked_close": float(nav_open_close[-1] / start_nav - 1),
        "mdd_close": drawdown(nav_open_close[::2]),
        "mdd_open_close": drawdown(nav_open_close),
        "win": float(np.mean(returns > 0)) if trades else None,
        "mean": float(returns.mean()) if trades else None,
        "std": float(returns.std(ddof=1)) if len(trades) > 1 else None,
        "worst_trade": float(min(returns)) if trades else None,
        "without_best3": compound(np.sort(returns)[:-3]),
        "cost_sensitivity": {
            str(cost): compound((1 + returns) * (1 - cost) / (1 + cost) - 1)
            for cost in (0.001, 0.0025)
        },
    }


def best_ties(rows, scorer, minimum=0):
    qualified = [(i, scorer(row)) for i, row in enumerate(rows) if row["trades"] >= minimum]
    qualified = [(i, score) for i, score in qualified if score is not None]
    if not qualified:
        return []
    best = max(score for _, score in qualified)
    return [i for i, score in qualified if abs(score - best) <= TOL]


def aggregate(rows):
    keys = ("trades", "cum", "mdd", "cum_marked_close", "mdd_open_close")
    return {
        "average": {key: float(np.mean([row[key] for row in rows])) for key in keys},
        "worst": {key: min(row[key] for row in rows) for key in keys},
    } if rows else {"average": None, "worst": None}


def ranked_group(indices, configs, rows, score):
    return {
        "ties": len(indices),
        "score": max(score(rows[i]) for i in indices) if indices else None,
        "rows": [{"config": configs[i], **rows[i]} for i in indices],
        **aggregate([rows[i] for i in indices]),
    }


def month_periods(start, stop):
    for month in pd.period_range(start, stop - pd.Timedelta(days=1), freq="M"):
        yield month, month.start_time, min((month + 1).start_time, stop)


def monthly_metrics(path, start, stop):
    return {str(month): metrics(path, a, b) for month, a, b in month_periods(start, stop)}


def quarterly_forward(account, configs):
    training = [
        metrics(account.run(JULY, i, stop=TRAIN_CUT), JULY, TRAIN_CUT)
        for i in range(len(configs))
    ]
    tied = best_ties(training, lambda row: row["cum"], minimum=1)
    tested = [metrics(account.run(OCTOBER, i), OCTOBER, account.last) for i in tied]
    return {
        "selection": "원 수익 최대, 닫힌 거래 1건 이상. 9/30 청산 제외.",
        "train_start": str(JULY.date()),
        "train_end_exclusive": str(TRAIN_CUT.date()),
        "test_start": str(OCTOBER.date()),
        "test_end": str((account.last - pd.Timedelta(days=1)).date()),
        "train_ties": ranked_group(tied, configs, training, lambda row: row["cum"]),
        "q4": {
            "rows": [{"config": configs[i], **row} for i, row in zip(tied, tested)],
            **aggregate(tested),
        },
    }


def rolling_forward(account, configs):
    schedule = {}
    selections = {}
    for month, start, _ in month_periods(JULY, account.last):
        train = (month - 2).start_time
        rows = [
            metrics(account.run(train, i, stop=start), train, start)
            for i in range(len(configs))
        ]
        tied = best_ties(rows, lambda row: row["cum"], minimum=1)
        schedule[month] = tied[0] if tied else None
        selections[str(month)] = {
            "train_start": str(train.date()), "train_end_exclusive": str(start.date()),
            "ties": len(tied), "train_best": rows[tied[0]]["cum"] if tied else None,
            "config": configs[tied[0]] if tied else None,
        }
    path = account.run(JULY, schedule=schedule)
    return {
        "selection": "직전 완료 두 달의 청산 거래 복리 최대. 동률이면 고정 격자의 첫 설정. 청산 거래가 없으면 신규 진입 대기.",
        "total": metrics(path, JULY, account.last),
        "months": {
            month: {**selection, "test": row}
            for (month, selection), row in zip(
                selections.items(), monthly_metrics(path, JULY, account.last).values(),
            )
        },
    }


def entry_dict(entry, panel, configs):
    return {
        "symbol": panel.tradable[entry.symbol_idx],
        "config": configs[entry.config_idx],
        "entry_signal": str(entry.signal_day.date()),
        "entry_day": str(entry.day.date()), "entry_price": entry.price,
    }


def trade_dict(trade, panel, configs):
    return {
        **entry_dict(trade.entry, panel, configs),
        "exit_signal": str(trade.exit_signal_day.date()), "exit_day": str(trade.exit_day.date()),
        "exit_price": trade.exit_price, "return": trade.ret,
    }


def evaluate(candidate):
    folder = CANDS / candidate.id
    module = import_module(f"paperlab.strategies.{candidate.slug}")
    panel, pinned = replica_panel(candidate, folder)
    original_weights, reproduction = load_baseline(candidate, panel, module)
    configs = settings(candidate, module.PARAMS)
    baseline_idx = configs.index(module.PARAMS)
    if candidate.extra == ("^VIX",):
        signals = [daily_signal(panel, module, params) for params in configs]
    else:
        signals = [monthly_signal(candidate, panel, params) for params in configs]
    choices = signals[baseline_idx].choice
    decision_rows = np.flatnonzero(choices >= 0)
    if not np.all(original_weights.to_numpy()[decision_rows, choices[decision_rows]] > 0):
        raise ValueError(f"{candidate.id}: 후보 선택이 원래 바구니에 속하지 않습니다.")

    account = Account(panel, signals)
    half_paths = [account.run(JULY, i) for i in range(len(configs))]
    half_comparison = metrics(half_paths[baseline_idx], JULY, account.last)
    fallback = half_comparison["trades"] < 15
    start = YEAR if fallback else JULY
    paths = [account.run(YEAR, i) for i in range(len(configs))] if fallback else half_paths
    rows = [metrics(path, start, account.last) for path in paths]
    base = rows[baseline_idx]
    base_path = paths[baseline_idx]
    q3 = metrics(base_path, JULY, OCTOBER)
    q4 = metrics(base_path, OCTOBER, account.last)
    h1 = metrics(account.run(YEAR, baseline_idx, stop=JULY), YEAR, JULY)
    max_point = ranked_group(
        best_ties(rows, lambda row: row["cum"]), configs, rows, lambda row: row["cum"],
    )

    def vol_score(row):
        return row["cum"] / abs(row["mdd"]) if row["mdd"] < 0 else None

    vol_best = ranked_group(best_ties(rows, vol_score, minimum=15), configs, rows, vol_score)
    vol_best["min_trades"] = 15
    vol_best["zero_drawdown"] = [
        {"config": params, "trades": row["trades"], "cum": row["cum"]}
        for params, row in zip(configs, rows) if row["mdd"] == 0 and row["trades"] > 0
    ]
    vol_best["no_trades_configs"] = sum(row["trades"] == 0 for row in rows)
    forward = quarterly_forward(account, configs)
    forward["rolling_2m"] = rolling_forward(account, configs)
    test = forward["q4"]["average"]
    checks = {
        "baseline_positive": base["cum"] > 0,
        "q3_positive": q3["cum"] > 0,
        "q4_positive": q4["cum"] > 0,
        "forward_q4_positive": test is not None and test["cum"] > 0,
        "baseline_min_trades_15": base["trades"] >= 15,
    }
    pending = entry_dict(base_path.open_entry, panel, configs) if base_path.open_entry else None
    if pending is not None:
        pending["exit_signal"] = str(base_path.pending_exit.date()) if base_path.pending_exit else None
        final_close = account.close[-1, base_path.open_entry.symbol_idx]
        pending["last_session_close"] = float(final_close) if np.isfinite(final_close) else None

    differences = (
        "같은 비용과 같은 캐시에서 원 바구니 수치(전체·상하반기·3·4분기 수익과 낙폭)를 재현했다. "
        "한 자리 수치와의 차이는 바구니 일별 등비중과 종목 한 곳의 청산 거래 복리, 그리고 평가 구간의 차이다."
        if reproduction["matching"] else
        "원 바구니 기록과 일치하지 않은 항목은 original_reproduction.differences에 남겼다."
    )
    run_note = (
        f"7월 시작 기본형의 청산이 {half_comparison['trades']}건이어서 2026년 전체로 평가했다."
        if fallback else "7월 시작 기본형의 청산이 15건 이상이라 하반기를 본 구간으로 삼았다."
    )
    monthly_note = (
        "월 첫 거래일에 청산을 결정하는 동안 같은 날 확정한 교체 신호는 건너뛴다. "
        "청산한 다음에 확정되는 월초 신호만 진입에 사용한다."
    )
    notes = [*COMMON_NOTES, differences, run_note, *candidate.notes]
    if candidate.slug in ("lottery_low_max", "twin_low_ivol"):
        notes.append(monthly_note)
    distinct_paths = len({
        (tuple((t.entry.symbol_idx, t.entry.day, t.exit_day) for t in path.trades),
         (path.open_entry.symbol_idx, path.open_entry.day) if path.open_entry else None)
        for path in paths
    })
    end_date = str((account.last - pd.Timedelta(days=1)).date())
    result = {
        "id": candidate.id,
        "source_folder": "data/paperlab",
        "rule": {"description": candidate.rule, "base_config": module.PARAMS,
                 "ties": "유니버스 원본 열 순서, IVOL만 코드와 같이 12자리 반올림"},
        "window": {"start": str(start.date()), "end": end_date, "timezone": "America/New_York",
                   "used_full_year_due_to_few_trades": fallback},
        "baseline_rule_metrics": {**base, "h1": h1, "h2_fresh": half_comparison, "q3": q3, "q4": q4,
                                  "cost_per_side": 0.0},
        "max_point": max_point,
        "vol_adjusted_best": vol_best,
        "forward": forward,
        "monthly": monthly_metrics(base_path, start, account.last),
        "configs_tested": len(configs),
        "overfit_line": None,
        "data_inputs": {"manifest": relative(folder / "inputs_manifest.json"),
                        "sha12": manifest.sha12(pinned), "universe_size": len(panel.tradable),
                        "cache_day": CACHE_DAY, "last_data_session": end_date},
        "implementable_kst": KST,
        "tradingview_ready": False,
        "notes": notes,
        "original_reproduction": reproduction,
        "promising": all(checks.values()),
        "promising_checks": checks,
        "grid": [{"config": params, **row} for params, row in zip(configs, rows)],
        "distinct_one_slot_paths": distinct_paths,
        "baseline_trade_ledger": [trade_dict(t, panel, configs) for t in base_path.trades],
        "baseline_open_position": pending,
        "missing_open_counts": {"skipped_entries": base_path.skipped_entries, "delayed_exit_sessions": base_path.delayed_exits},
    }
    replace_json(folder / "results/result.json", result)
    update_card(folder, result, run_note, differences)
    return result


def pct(value):
    return "—" if value is None else f"{value:+.2%}"


def update_card(folder, result, run_note, differences):
    target = folder / "card.md"
    registered = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.startswith("<") or line.startswith("**입력 해시"):
            break
        registered.append(line)
    registered = [line for line in registered if not line.startswith("**결론**")]
    while len(registered) > 2 and not registered[2]:
        del registered[2]
    baseline = result["baseline_rule_metrics"]
    maximum = result["max_point"]
    vol = result["vol_adjusted_best"]
    forward = result["forward"]
    q4_forward = forward["q4"]
    q4_avg = q4_forward["average"]
    q4_worst = q4_forward["worst"]
    verdict = "해당" if result["promising"] else "미달"
    registered[2:2] = [(
        f"**결론** — promising {verdict}. 기본형은 {baseline['trades']}거래, "
        f"한 자리 {pct(baseline['cum'])}, 거래 낙폭 {pct(baseline['mdd'])}, 10~12월 {pct(baseline['q4']['cum'])}."
    ), ""]
    worst = baseline["worst_trade"]
    last = result["window"]["end"]
    top_label = f"{maximum['ties']}설정 공동 1위" if maximum["ties"] > 1 else "1개 설정"
    top_vol = vol["score"]
    none = "청산 거래 15건 이상·음의 낙폭인 설정 없음"
    max_params = json.dumps(maximum["rows"][0]["config"], ensure_ascii=False)
    vol_text = (
        f"{top_vol:.3f}배, {vol['ties']}설정 공동 1위, 첫 설정 "
        f"{json.dumps(vol['rows'][0]['config'], ensure_ascii=False)}, "
        f"누적 평균 {pct(vol['average']['cum'])} / 최악 {pct(vol['worst']['cum'])}, "
        f"낙폭 평균 {pct(vol['average']['mdd'])} / 최악 {pct(vol['worst']['mdd'])}"
        if top_vol is not None else none
    )
    forward_text = (
        f"{forward['train_ties']['ties']}개 동률, 10~12월 평균 {pct(q4_avg['cum'])} / 최악 {pct(q4_worst['cum'])}"
        if q4_avg is not None else "7~9월 훈련에 청산 거래가 없어 선택 불가"
    )
    origin = result["original_reproduction"]
    raw = origin["windows"]
    rows = [
        f"**입력 해시 {result['data_inputs']['sha12']}** · 편도 비용 0% · 미국 거래일 기준",
        "",
        "| 항목 | 결과 |",
        "|---|---|",
        f"| 본 구간 | {result['window']['start']}~{last}, {baseline['trades']}건 |",
        f"| 원래 바구니 | 전체 {pct(raw['full']['reproduced']['strategy'])}, 하반기 {pct(raw['h2']['reproduced']['strategy'])}, 4분기 {pct(raw['q4']['reproduced']['strategy'])}, 전체 낙폭 {pct(raw['full']['reproduced']['mdd'])} |",
        f"| 한 자리 기본형 | 복리 {pct(baseline['cum'])}, 거래 낙폭 {pct(baseline['mdd'])}, 시가·종가 평가 낙폭 {pct(baseline['mdd_open_close'])}, 종가 평가 누적 {pct(baseline['cum_marked_close'])} |",
        f"| 거래 분포 | 승률 {pct(baseline['win'])}, 평균 {pct(baseline['mean'])}, 표준편차 {pct(baseline['std'])}, 최악 {pct(worst)}, 최고 3거래 제외 {pct(baseline['without_best3'])} |",
        f"| 구간별 청산 복리 | 상반기 {pct(baseline['h1']['cum'])}, 7~9월 {pct(baseline['q3']['cum'])}, 10~12월 {pct(baseline['q4']['cum'])} |",
        f"| 구간별 종가 평가 | 7~9월 {pct(baseline['q3']['cum_marked_close'])}, 10~12월 {pct(baseline['q4']['cum_marked_close'])} |",
        "| 월별 청산 복리 | " + " · ".join(
            f"{month[-2:]}월 {pct(row['cum'])}({row['trades']}건)" for month, row in result["monthly"].items()
        ) + " |",
        f"| 비용 민감도 | 편도 0.10% {pct(baseline['cost_sensitivity']['0.001'])}, 편도 0.25% {pct(baseline['cost_sensitivity']['0.0025'])} |",
        f"| 원 수익 최대 | {top_label}, 첫 설정 {max_params}, 누적 평균 {pct(maximum['average']['cum'])} / 최악 {pct(maximum['worst']['cum'])}, 낙폭 평균 {pct(maximum['average']['mdd'])} / 최악 {pct(maximum['worst']['mdd'])} |",
        f"| 변동성 조정 1위 | {vol_text} |",
        f"| 한 번도 안 진 설정 | 청산 거래가 있고 낙폭이 0인 설정 {len(vol['zero_drawdown'])}개, 거래가 없는 설정 {vol['no_trades_configs']}개 |",
        f"| 7~9월 선택 → 10~12월 | {forward_text} |",
        f"| 직전 2개월 이동 전방 | 하반기 {forward['rolling_2m']['total']['trades']}건, 청산 복리 {pct(forward['rolling_2m']['total']['cum'])}, 종가 평가 {pct(forward['rolling_2m']['total']['cum_marked_close'])} |",
        "",
        f"- {run_note} 원본 캐시는 12/08 미국장으로 끝난다.",
        f"- {differences}",
        f"- 시험 설정 {result['configs_tested']}개에서 서로 다른 한 자리 거래 경로는 {result['distinct_one_slot_paths']}개였다. 2026년 12월 4일 구성 명단의 생존편향이 있다.",
        "- 월·분기 거래 수익은 청산일에 모아 계산하고 미청산 거래는 종가 평가로 표시한다. 앞→뒤에서는 9/30에 청산한 거래도 훈련에서 제외했다.",
        "- 다음 시가 22:30·23:30 KST 모두 주문 시간 안이다. 동일 시가 체결은 호가와 지정가에 좌우되며, 전 종목의 횡단면 순위가 필요해 단일 차트 지표로 준비되지 않았다.",
    ]
    target.write_text("\n".join(registered).rstrip() + "\n\n" + "\n".join(rows) + "\n", encoding="utf-8")


def replace_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def summarize(results):
    rows = []
    for result in results:
        base = result["baseline_rule_metrics"]
        forward = result["forward"]["q4"]
        maximum = result["max_point"]
        rows.append({
            "id": result["id"], "window": result["window"], "trades": base["trades"],
            "cum": base["cum"], "mdd": base["mdd"], "mdd_open_close": base["mdd_open_close"],
            "q3": base["q3"]["cum"], "q4": base["q4"]["cum"],
            "q4_marked_close": base["q4"]["cum_marked_close"],
            "forward_q4": forward["average"]["cum"] if forward["average"] else None,
            "forward_q4_worst": forward["worst"]["cum"] if forward["worst"] else None,
            "max_cum": maximum["score"],
            "max_configs": [row["config"] for row in maximum["rows"]],
            "vol_adjusted_best": result["vol_adjusted_best"],
            "rolling_2m_cum": result["forward"]["rolling_2m"]["total"]["cum"],
            "promising": result["promising"], "promising_checks": result["promising_checks"],
            "original_reproduced": result["original_reproduction"]["matching"],
            "result": relative(CANDS / result["id"] / "results/result.json"),
        })
    replace_json(CANDS / "p2_paper_summary.json", {
        "family": "p2_paper", "candidates": rows,
        "promising": [row["id"] for row in rows if row["promising"]],
    })


def main(candidate_id=None):
    selected = [item for item in CANDIDATES if candidate_id in (None, item.id)]
    if not selected:
        raise ValueError(f"알 수 없는 후보: {candidate_id}")
    outcomes = []
    for candidate in selected:
        result = evaluate(candidate)
        outcomes.append(result)
        base = result["baseline_rule_metrics"]
        print(f"{candidate.id}: {base['trades']}건 {pct(base['cum'])} "
              f"낙폭 {pct(base['mdd'])} 4분기 {pct(base['q4']['cum'])} promising={result['promising']}")
    if candidate_id is None:
        summarize(outcomes)


if __name__ == "__main__":
    main()


