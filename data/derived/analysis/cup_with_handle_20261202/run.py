"""Point-in-time study of a 60-minute cup and handle approximation."""

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from desk.config import market_calendar

START = "2026-01-02"
END = "2026-12-01"  # exclusive
SYMBOLS = (
    "MU SNDK WDC STX NVDA AMD AVGO MRVL ARM ALAB CRDO TSM AMAT LRCX KLAC ASML "
    "ANET LITE COHR AAOI CIEN DELL SMCI VRT CRWV NBIS IREN MSFT GOOGL AMZN META ORCL PLTR"
).split()
NAME = ("Open", "High", "Low", "Close")
HORIZON = 35
SEOUL = "Asia/Seoul"
NY = "America/New_York"
# The vendor's minute bars stop at 12:10 and resume at 13:52 NY on Nov 5.
NOV5_GAP = pd.date_range("2026-11-05 16:30Z", periods=3, freq="h").as_unit("ns")


def download(cache, repair_only=False):
    import yfinance as yf

    cache.mkdir(parents=True, exist_ok=True)
    symbols = SYMBOLS + ["ANT"]
    for offset in range(0, len(symbols), 7):
        batch = symbols[offset:offset + 7]
        for start, interval, suffix in ((START, "60m", ""), ("2026-11-05", "15m", "_repair")):
            if repair_only and not suffix:
                continue
            prices = yf.download(
                batch, start=start, end=END, interval=interval, auto_adjust=False,
                prepost=False, progress=False, group_by="ticker", threads=4, timeout=15,
            )
            for symbol in batch:
                frame = prices[symbol].dropna(subset=list(NAME))
                if frame.empty:
                    raise ValueError(f"{symbol}: no {interval} bars returned")
                frame.to_csv(cache / f"{symbol}{suffix}.csv")


def regular_grid():
    cal = market_calendar()
    starts, ends = [], []
    last_day = pd.Timestamp(END) - pd.Timedelta(days=1)
    for day in cal.sessions_in_range(START, last_day):
        opening, closing = cal.session_open(day), cal.session_close(day)
        bars = pd.date_range(opening, closing, freq="h", inclusive="left")
        starts.extend(bars)
        ends.extend(min(t + pd.Timedelta(hours=1), closing) for t in bars)
    return pd.Series(ends, index=pd.DatetimeIndex(starts))


def read_prices(path):
    raw = pd.read_csv(path, index_col=0)
    raw.index = pd.to_datetime(raw.index, utc=True).as_unit("ns")
    return raw


def read_bars(path, repair, grid, partial=False):
    raw = read_prices(path)
    if partial:  # ANT did not open on the first morning until 11:30 NY.
        raw = raw.loc[raw["Volume"] > 0]
    expected = grid.index[grid.index >= raw.index.min()] if partial else grid.index
    missing = expected.difference(raw.index)
    extra = read_prices(repair)
    repaired = []
    for start in missing:
        if start in NOV5_GAP:
            continue
        parts = pd.date_range(start, grid.loc[start], freq="15min", inclusive="left")
        sub = extra.reindex(parts)
        if sub.loc[:, list(NAME)].isna().any().any():
            raise ValueError(f"{path.stem}: missing 15-minute repair data at {start}")
        raw.loc[start, list(NAME)] = (
            sub["Open"].iloc[0], sub["High"].max(), sub["Low"].min(), sub["Close"].iloc[-1],
        )
        repaired.append(start.isoformat())
    raw = raw.sort_index()
    if not raw.index.difference(expected).empty or not raw.index.is_unique:
        raise ValueError(f"{path.stem}: unexpected regular-session bar coverage")
    bars = raw.reindex(expected).loc[:, list(NAME)]
    unavailable = bars.index.intersection(NOV5_GAP)
    bars.loc[unavailable] = np.nan
    observed = bars.drop(index=unavailable)
    o, h, l, c = observed.to_numpy().T
    if not (np.isfinite(observed).all().all() and (l > 0).all()
            and (l <= np.minimum(o, c)).all() and (h >= np.maximum(o, c)).all()):
        raise ValueError(f"{path.stem}: invalid OHLC")
    return bars, repaired, [t.isoformat() for t in unavailable]


@dataclass(frozen=True)
class Signal:
    bar: int
    rim: int
    stop: float
    pivot: float
    left: int | None = None
    bottom: int | None = None


def cup(h, l, c, rim, left):
    # Find the deepest interior low after the left high.
    bottom = left + 1 + int(l[left + 1:rim].argmin())
    left_leg, right_leg = bottom - left, rim - bottom
    if min(left_leg, right_leg) < 4 or max(left_leg, right_leg) > 3 * min(left_leg, right_leg):
        return None
    depth = h[left] - l[bottom]
    if not 0.05 <= depth / h[left] <= 0.28:
        return None
    if not h[left] - 0.40 * depth <= h[rim] <= h[left] + 0.15 * depth:
        return None
    if h[rim] < h[bottom + 1:rim].max():
        return None
    if np.count_nonzero(c[left + 1:rim] <= l[bottom] + 0.35 * depth) < 3:
        return None
    return bottom, depth


def possible_lefts(high, rim, shape):
    if shape == "strict":
        if rim >= 30:
            left = rim - 30 + int(high[rim - 30:rim].argmax())
            if rim - left >= 10:
                yield left
        return
    for left in range(rim - 10, max(2, rim - 30) - 1, -1):
        if high[left] == high[left - 2:left + 3].max():
            yield left


def find_signals(bars, shape="strict"):
    _, h, l, c = bars.to_numpy().T
    signals = []
    for i in range(33, len(bars)):
        if not np.isfinite(c[max(0, i - 37):i + 1]).all():
            continue
        for handle_bars in range(2, 7):
            rim = i - handle_bars - 1
            if rim < 12:
                continue
            pivot = h[rim]
            if not c[i - 1] <= pivot < c[i] or h[rim + 1:i].max() > pivot:
                continue
            stop = l[rim + 1:i].min()
            pullback = pivot - stop
            if not 0.005 <= pullback / pivot <= 0.10:
                continue
            if shape == "breakout":
                if rim >= 30 and pivot >= h[rim - 10:rim].max():
                    signals.append(Signal(i, rim, stop, pivot))
                    break
                continue
            for left in possible_lefts(h, rim, shape):
                geometry = cup(h, l, c, rim, left)
                if geometry:
                    bottom, depth = geometry
                    if 0.10 <= pullback / depth <= 0.45:
                        signals.append(Signal(i, rim, stop, pivot, left, bottom))
                        break
            if signals and signals[-1].bar == i:
                break  # choose the shortest qualifying handle at this close
    return signals


def manual_time(stamp):
    return stamp.tz_convert(SEOUL).hour >= 8


def resolve(ohlc, entry, stop, target, last):
    for i in range(entry, last + 1):
        opening, high, low, _ = ohlc[i]
        if not np.isfinite(opening):
            return i, None, "data_gap"
        if opening <= stop:
            return i, opening, "stop_gap"
        if opening >= target:
            return i, opening, "target_gap"
        if low <= stop:
            return i, stop, "stop"
        if high >= target:
            return i, target, "target"
    return last, ohlc[last, 3], "time"


def simulate(symbol, bars, closes, signals, target_r, mode, allow_partial=False):
    stamps = bars.index
    ohlc = bars.to_numpy()
    ny_dates = np.asarray(stamps.tz_convert(NY).date)
    free_at = 0
    trades = []
    for signal in signals:
        i = signal.bar
        confirm = closes.iloc[i]
        if free_at > i:
            continue
        entry = i + 1
        if mode == "direct" and not manual_time(confirm):
            continue
        if mode == "deferred":
            entry = ny_dates.searchsorted(ny_dates[i], side="right")
        last = entry + HORIZON - 1
        partial = last >= len(bars)
        if entry >= len(bars) or (partial and not allow_partial):
            continue  # common right-censoring rule, even if a trade would have exited sooner
        if mode == "direct" and (ny_dates[entry] != ny_dates[i] or not manual_time(stamps[entry])):
            continue
        if mode == "deferred":
            lows = ohlc[i + 1:entry, 2]
            if not manual_time(stamps[entry]) or not (lows > signal.stop).all():
                continue
        price = ohlc[entry, 0]
        risk = price - signal.stop
        if not np.isfinite(risk) or risk <= 0:
            continue
        target = price + target_r * risk
        out, fill, reason = resolve(ohlc, entry, signal.stop, target, min(last, len(bars) - 1))
        if partial and reason == "time":
            fill, reason = None, "pending"
        free_at = out + 1
        trades.append(dict(
            ticker=symbol, signal=confirm.tz_convert(NY).isoformat(),
            entry=stamps[entry].tz_convert(NY).isoformat(),
            exit_bar=stamps[out].tz_convert(NY).isoformat(),
            last_possible_exit=None if partial else closes.iloc[last].tz_convert(NY).isoformat(),
            direct_possible=bool(ny_dates[entry] == ny_dates[i] and manual_time(confirm)
                                 and manual_time(stamps[entry])),
            **{point: stamps[j].tz_convert(NY).isoformat() if j is not None else None
               for point, j in (("left", signal.left), ("bottom", signal.bottom), ("rim", signal.rim))},
            price=price, pivot=signal.pivot, stop=signal.stop, target=target, fill=fill,
            reason=reason, ret=fill / price - 1 if fill is not None else None,
            outcome_r=(fill - price) / risk if fill is not None else None,
        ))
    return trades


def metrics(trades):
    unresolved = len([t for t in trades if t["ret"] is None])
    trades = [t for t in trades if t["ret"] is not None]
    if not trades:
        return {"n": 0, "unresolved": unresolved}
    gains = np.array([t["ret"] for t in trades])
    n = len(gains)
    wins = int((gains > 1e-9).sum())
    p = wins / n
    z = 1.96
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return dict(n=n, unresolved=unresolved, wins=wins, rate=p, rate_ci95=[center-radius, center+radius],
                avg=float(gains.mean()), avg_after_20bp=float(gains.mean() - 0.002),
                wins_after_20bp=int((gains > 0.002 + 1e-9).sum()),
                avg_r=float(np.mean([t["outcome_r"] for t in trades])),
                target=sum(t["reason"].startswith("target") for t in trades),
                stop=sum(t["reason"].startswith("stop") for t in trades),
                time=sum(t["reason"] == "time" for t in trades),
                distinct_signal_days=len({t["signal"][:10] for t in trades}))


def window(trades, start, end):
    return [t for t in trades if start <= t["entry"][:10] < end]


def rolling(all_trades, prefix):
    rows = []
    for month in pd.date_range("2026-07-01", "2026-11-01", freq="MS"):
        now = month.date().isoformat()
        prior = (month - pd.DateOffset(months=2)).date().isoformat()
        following = (month + pd.DateOffset(months=1)).date().isoformat()
        choices = {}
        for setting in (f"{prefix}_1r", f"{prefix}_1_5r"):
            eligible = [t for t in window(all_trades[setting], prior, now)
                        if t["last_possible_exit"][:10] < now]
            choices[setting] = metrics(eligible)
        selected = max(choices, key=lambda k: choices[k].get("avg_r", -np.inf))
        rows.append(dict(month=now[:7], selection=selected, prior=choices,
                         forward=metrics(window(all_trades[selected], now, following))))
    return rows


def run(cache):
    grid = regular_grid()
    settings = {
        "cup_1r": ("strict", 1.0, "all"),
        "cup_1_5r": ("strict", 1.5, "all"),
        "direct_1r": ("strict", 1.0, "direct"),
        "deferred_1r": ("strict", 1.0, "deferred"),
        "local_1r": ("local", 1.0, "all"),
        "local_1_5r": ("local", 1.5, "all"),
        "local_direct_1r": ("local", 1.0, "direct"),
        "local_deferred_1r": ("local", 1.0, "deferred"),
        "breakout_1r": ("breakout", 1.0, "all"),
    }
    all_trades = {mode: [] for mode in settings}
    partials = {"cup_1r": [], "local_1r": []}
    sources, ant = {}, {}
    for symbol in SYMBOLS + ["ANT"]:
        path = cache / f"{symbol}.csv"
        repair = cache / f"{symbol}_repair.csv"
        bars, repaired, unavailable = read_bars(path, repair, grid, partial=symbol == "ANT")
        closes = grid.loc[bars.index]
        sources[symbol] = dict(observed_bars=len(bars) - len(unavailable), first=bars.index[0].isoformat(),
                               last=bars.index[-1].isoformat(), last_hour_close=bars["Close"].iloc[-1],
                               sha256=sha256(path.read_bytes()).hexdigest(),
                               repaired_starts=repaired,
                               unavailable_starts=unavailable,
                               repair_sha256=sha256(repair.read_bytes()).hexdigest())
        if symbol == "ANT":
            for shape in ("strict", "local"):
                signals = find_signals(bars, shape)
                ant[shape] = dict(
                    signals=[asdict(sig) | {"confirmation": closes.iloc[sig.bar].tz_convert(NY).isoformat()}
                             for sig in signals],
                    replay=simulate(symbol, bars, closes, signals, 1.0, "all", allow_partial=True),
                )
            continue
        candidates = {shape: find_signals(bars, shape) for shape in ("strict", "local", "breakout")}
        for key, (shape, multiple, mode) in settings.items():
            simulated = simulate(symbol, bars, closes, candidates[shape], multiple, mode,
                                 allow_partial=key in partials)
            if key in partials:
                partials[key].extend(t for t in simulated if t["last_possible_exit"] is None)
            all_trades[key].extend(t for t in simulated if t["last_possible_exit"] is not None)
    intervals = {
        "jan_jun": (START, "2026-07-01"),
        "jul_sep": ("2026-07-01", "2026-10-01"),
        "oct_nov": ("2026-10-01", END),
        "nov": ("2026-11-01", END),
    }
    overview = {
        key: {"all": metrics(trades),
              **{label: metrics(window(trades, *bounds)) for label, bounds in intervals.items()}}
        for key, trades in all_trades.items()
    }
    by_ticker = {
        setting: {
            s: {label: metrics(window([t for t in all_trades[setting] if t["ticker"] == s], *bounds))
                for label, bounds in {"all": (START, END), "oct_nov": intervals["oct_nov"]}.items()}
            for s in SYMBOLS
        }
        for setting in partials
    }
    results = dict(source="Yahoo Finance via yfinance, regular session 60m",
                   periods=intervals, overview=overview, by_ticker=by_ticker,
                   rolling={prefix: rolling(all_trades, prefix) for prefix in ("cup", "local")},
                   ant=ant, latest_partial={k: metrics(v) for k, v in partials.items()}, sources=sources)
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    all_trades.update({f"latest_{setting}": partial for setting, partial in partials.items()})
    pd.DataFrame([{"setting": key, **trade} for key, trades in all_trades.items() for trade in trades]
                 ).sort_values(["setting", "entry", "ticker"]).to_csv(HERE / "trades.csv", index=False)


def self_check():
    price = np.array([[100, 106, 94, 104], [90, 110, 89, 101]], dtype=float)
    assert resolve(price, 0, 95, 105, 0) == (0, 95, "stop")
    assert resolve(price, 1, 95, 105, 1) == (1, 90, "stop_gap")
    assert resolve(price, 0, 90, 110, 0) == (0, 104, "time")
    assert manual_time(pd.Timestamp("2026-10-29 14:30Z"))
    assert not manual_time(pd.Timestamp("2026-11-03 15:30Z"))
    grid = regular_grid()
    early = grid.loc["2026-11-27"]
    assert len(early) == 4 and str(early.iloc[-1]) == "2026-11-27 18:00:00+00:00"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / "cache")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--download", action="store_true")
    modes.add_argument("--download-repair", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.download or args.download_repair:
        download(args.cache, repair_only=args.download_repair)
    run(args.cache)
