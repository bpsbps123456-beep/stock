"""두 데스크 후보의 거래일, 한 자리 수익 집계와 전방 시험."""
from dataclasses import dataclass
from pathlib import Path
import json
import sys

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
CANDS = HERE.parents[2]
ROOT = HERE.parents[7]
SOURCE = ROOT / "data/derived/analysis/kalman_zones"
sys.path[:0] = [str(ROOT), str(SOURCE / "code")]
from gbrc import manifest
from core import SYMS

ET = "America/New_York"
MAIN = "2026-07-01"
END = "2026-12-11"
SYMS = tuple(SYMS)
OVERNIGHT = "desk-seven-overnight-limit2-tp1"
KALMAN = "desk-seven-kalman-240m"
OHLC = ["Open", "High", "Low", "Close"]
SIP = ROOT / "data/derived/analysis/alpaca_sip/cache"


def market_calendar():
    return xcals.get_calendar("XNYS", start="2025-10-01", end=END)


def setup(candidate, result_inputs):
    folders = [SIP / name for name in ("alp1m_2026h1", "alp1m", "alp1m_2026q4")]
    folders.append(CANDS / OVERNIGHT / "cache/sip_dec08_10")
    if candidate == KALMAN:
        folders[:0] = [SIP / "alp1m_2025", CANDS / KALMAN / "cache/sip_warmup"]
    def symbol_paths(symbol):
        used = folders
        if symbol == "SNDK":
            used = [folder for folder in folders if folder.name not in ("alp1m_2026h1", "alp1m")]
            used = [*used, SIP / "alp1m_fill2026"]
        return [folder / f"{symbol}.parquet" for folder in used]

    paths = [path for symbol in SYMS for path in symbol_paths(symbol)]
    manifest_path = CANDS / candidate / "inputs_manifest.json"
    if manifest_path.exists():
        data = manifest.verify(manifest_path)
        if {item["path"] for item in data["files"]} != {
            path.relative_to(ROOT).as_posix() for path in paths + result_inputs
        }:
            raise manifest.ManifestMismatch("재시험 입력 경로가 등록 목록과 다르다")
    else:
        data = manifest.write(manifest_path, paths + result_inputs, "Alpaca SIP 분할 조정 1분봉 및 원 연구 결과")

    calendar = market_calendar()
    start = "2025-10-01" if candidate == KALMAN else "2025-12-10"
    schedule = calendar.schedule.loc[start:"2026-12-10"]
    halfs = set(schedule.index[schedule.close.dt.tz_convert(ET).dt.hour == 13].date)
    frames = {}
    for symbol in SYMS:
        pieces = []
        for path in symbol_paths(symbol):
            piece = pd.read_parquet(path, columns=OHLC)
            if symbol == "SNDK" and path.parent.name == "alp1m_2025":
                # 2026-10-29 8:1 분할 반영 전 캐시다. 2025년 10월 예열 자료만 쓴다.
                piece = piece / 8
            pieces.append(piece)
        minute = pd.concat(pieces)
        minute.index = minute.index.tz_convert(ET)
        minute = minute.sort_index().loc[start:"2026-12-10"]
        if minute.index.has_duplicates:
            raise ValueError(f"{symbol}: SIP 입력 기간이 중복된다")
        frames[symbol] = minute[minute.index.normalize().tz_localize(None).isin(schedule.index)]
    return frames, schedule, halfs, {"manifest": manifest_path.relative_to(ROOT).as_posix(),
                                     "sha12": manifest.sha12(data), "files": data["files"]}


def aggregate(frame, schedule, step=5, post=False):
    """구간마다 미국 현지 시각 기준으로 봉을 만들고 조기폐장 시 정규장을 자른다."""
    op = frame.index.normalize()
    m = frame.index.hour * 60 + frame.index.minute
    close_minutes = schedule.close.dt.tz_convert(ET).dt.hour.mul(60)
    close = close_minutes.reindex(op.tz_localize(None)).to_numpy()
    regular = (m >= 570) & (m < close)
    pre = (m >= 240) & (m < 570)
    post_mask = (m >= close) & (m < 1200)
    use = pre | regular | (post & post_mask)
    anchor = np.where(pre, 240, np.where(regular, 570, close))
    label = op[use] + pd.to_timedelta((anchor + (m - anchor) // step * step)[use], unit="min")
    return frame.loc[use].groupby(label).agg({"Open": "first", "High": "max",
                                              "Low": "min", "Close": "last"})


class Tape:
    def __init__(self, frames, schedule):
        index = self.index = pd.DatetimeIndex(sorted(set().union(*(frame.index for frame in frames.values()))))
        day_labels = index.normalize().tz_localize(None)
        minutes = index.hour * 60 + index.minute
        day_closes = schedule.close.dt.tz_convert(ET).dt.hour.mul(60).reindex(day_labels).to_numpy()
        self.d = schedule.index.get_indexer(day_labels)
        self.dates = schedule.index.strftime("%Y-%m-%d").to_numpy()
        self.reg = (minutes >= 570) & (minutes < day_closes)
        self.pre = minutes < 570
        self.first = minutes == 570
        self.awake = index.tz_convert("Asia/Seoul").hour.to_numpy() >= 8
        arr = np.stack([frames[symbol].reindex(index)[OHLC].to_numpy(float) for symbol in SYMS], axis=1)
        self.o, self.h, self.l, self.c = arr.transpose(2, 0, 1)
        if np.isnan(self.o[self.first]).any() or np.count_nonzero(self.first) != len(schedule):
            raise ValueError("한 종목 이상 정규장 개장 봉이 비어 있다")
        self.last = (minutes == day_closes - 5) & self.reg
        if np.isnan(self.c[self.last]).any() or np.count_nonzero(self.last) != len(schedule):
            raise ValueError("한 종목 이상 정규장 마지막 5분 봉이 비어 있다")
        self.close = self.c[self.last]

    def bounds(self, start, stop):
        return np.searchsorted(self.dates, [start, stop])


@dataclass(frozen=True)
class Trade:
    symbol: str
    entry: str
    exit: str
    buy: float
    sell: float
    buy_reason: str
    sell_reason: str


class Account:
    def __init__(self, tape):
        self.tape = tape
        self.symbol = -1
        self.entry = None
        self.trades = []
        self.daily = {}
        self.cash = 1.0

    def buy(self, j, symbol, px, reason):
        assert self.symbol < 0 and px > 0
        self.symbol = symbol
        self.entry = (self.tape.index[j].isoformat(), float(px), reason)

    def sell(self, j, px, reason):
        assert self.symbol >= 0 and px > 0
        entry, buy, buy_reason = self.entry
        self.trades.append(Trade(SYMS[self.symbol], entry, self.tape.index[j].isoformat(),
                                 buy, float(px), buy_reason, reason))
        self.cash *= px / buy
        self.symbol, self.entry = -1, None

    def mark(self, j):
        if self.tape.last[j]:
            price_ratio = self.tape.c[j, self.symbol] / self.entry[1] if self.entry else 1.0
            self.daily[self.tape.dates[self.tape.d[j]]] = float(self.cash * price_ratio)


def drawdown(values):
    eq = np.r_[1.0, values]
    return float(min(eq / np.maximum.accumulate(eq) - 1))


def summarize(trades):
    raw = np.array([trade.sell / trade.buy - 1 for trade in trades])
    worst = trades[int(raw.argmin())] if len(trades) else None
    return {
        "trades": len(trades),
        "cum": float(np.prod(1 + raw) - 1),
        "mdd": drawdown(np.cumprod(1 + raw)),
        "win": float(np.mean(raw > 0)) if len(raw) else None,
        "mean": float(np.mean(raw)) if len(raw) else None,
        "std": float(np.std(raw, ddof=1)) if len(raw) > 1 else None,
        "worst_trade": ({**vars(worst), "ret": float(raw.min())} if worst else None),
        "cum_without_top3": float(np.prod(1 + np.sort(raw)[:-3]) - 1),
        "cost_sensitivity": {
            str(cost): float(np.prod((1 + raw) * (1 - cost)**2) - 1) for cost in (0.001, 0.0025)
        },
    }


def metrics(account, close_before=END):
    result = summarize([trade for trade in account.trades if trade.exit[:10] < close_before])
    daily = [value for date, value in account.daily.items() if date < close_before]
    result.update(daily_close_mdd=drawdown(daily), daily_close_cum=daily[-1] - 1 if daily else 0.0)
    if close_before == END:
        result["open_position"] = (
            {"symbol": SYMS[account.symbol], "entry": account.entry[0], "buy": account.entry[1]}
            if account.entry else None
        )
    return result


def periods(account, start=MAIN):
    return {str(month): summarize([trade for trade in account.trades if trade.exit.startswith(str(month))])
            for month in pd.period_range(start, "2026-12", freq="M")}


def q3_q4(account):
    return {key: summarize([trade for trade in account.trades if lo <= trade.exit[:10] < hi])
            for key, lo, hi in [("q3", MAIN, "2026-10-01"), ("q4", "2026-10-01", END)]}


def select(rows, mode):
    if mode == "raw":
        scored = [(cfg, result["cum"]) for cfg, result in rows.items()]
    else:
        scored = [(cfg, result["cum"] / abs(result["mdd"])) for cfg, result in rows.items()
                  if result["trades"] >= 15 and result["mdd"] < 0]
    if not scored:
        return [], None
    best = max(score for _, score in scored)
    return [cfg for cfg, score in scored if np.isclose(score, best, rtol=0, atol=1e-12)], best


def winners(configs, cfg, rows, score):
    settings = [{"config": cfg(key), **rows[key]} for key in configs]
    returns = [row["cum"] for row in settings]
    return {"score": score, "settings": settings, "ties": len(settings),
            "mean_cum": float(np.mean(returns)) if settings else None,
            "worst_cum": min(returns) if settings else None}


def research(run, baseline, configurations, cfg):
    """각 확인은 정해진 날짜에 현금으로 시작하고 종료 이후의 수익을 쓰지 않는다."""
    recent_accounts = {key: run(key, MAIN, END) for key in configurations}

    def forward(train, test_start, test_stop):
        result = {}
        for mode in ("raw", "vol"):
            keys, score = select(train, mode)
            scored = {key: metrics(run(key, test_start, test_stop)) for key in keys}
            result[mode] = {
                "train_score": score,
                "training_winners": winners(keys, cfg, train, score),
                "test": winners(keys, cfg, scored, None),
            }
        return result

    training = {key: metrics(account, "2026-09-30") for key, account in recent_accounts.items()}
    advance = forward(training, "2026-10-01", END)
    advance.update(train_start=MAIN, train_close_before="2026-09-30", test_start="2026-10-01",
                   test_end_inclusive="2026-12-10")
    monthly_forward = {}
    for month in pd.period_range("2026-07", "2026-12", freq="M"):
        begin = str((month - 2).start_time.date())
        test_start = str(month.start_time.date())
        stop = min(END, str((month + 1).start_time.date()))
        train = {key: metrics(run(key, begin, test_start)) for key in configurations}
        monthly_forward[str(month)] = {"train_start": begin, "train_close_before": test_start,
                                       **forward(train, test_start, stop)}
    advance["rolling_previous_two_months"] = monthly_forward
    def evaluate(accounts, start):
        rows = {key: metrics(account) for key, account in accounts.items()}
        rule = accounts[baseline]
        return {
            "baseline_rule_metrics": {**rows[baseline], **q3_q4(rule)},
            "max_point": winners(*winner_args(rows, "raw", cfg)),
            "vol_adjusted_best": winners(*winner_args(rows, "vol", cfg)),
            "zero_drawdown_settings": [{"config": cfg(k), **m} for k, m in rows.items()
                                       if m["trades"] and m["mdd"] == 0],
            "monthly": periods(rule, start),
            "grid": [{"config": cfg(k), **{field: m[field] for field in ("cum", "mdd", "trades")}}
                     for k, m in rows.items()],
            "baseline_trades": [vars(trade) for trade in rule.trades],
        }

    result = evaluate(recent_accounts, MAIN)
    start = MAIN
    if result["baseline_rule_metrics"]["trades"] < 15:
        start = "2026-01-02"
        annual = evaluate({key: run(key, start, END) for key in configurations}, start)
        annual["jul_dec_retest"] = result
        result = annual
    result.update(window={"start": start, "end": "2026-12-10", "timezone": ET, "requested_start": MAIN},
                  forward=advance, configs_tested=len(configurations), overfit_line=None,
                  h1_reference=metrics(run(baseline, "2026-01-02", MAIN)))
    return result


def winner_args(rows, mode, cfg):
    settings, score = select(rows, mode)
    return settings, cfg, rows, score


def promising(result):
    base = result.get("jul_dec_retest", result)["baseline_rule_metrics"]
    future = result["forward"]["raw"]["test"]["worst_cum"]
    return base["trades"] >= 15 and all(x is not None and x > 0 for x in
                                        (base["cum"], base["q3"]["cum"], base["q4"]["cum"], future))


def write_json(path, result):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pct(value):
    return "—" if value is None else f"{value:+.2%}"
