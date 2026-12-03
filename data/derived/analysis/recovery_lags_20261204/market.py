"""Shared calendar, point-in-time signals, and reproducible closing example."""

from pathlib import Path
import sys

import exchange_calendars as xcals
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from premarket_recovery_20261204 import backtest as base
from recovery_loss_20261204 import backtest as loss

NEWS = HERE.parent / "news_recovery_20261204"
CAL = xcals.get_calendar("XNYS")
DAYS = [day.date().isoformat() for day in CAL.sessions_in_range("2026-06-02", "2026-12-08")]
LAST = "2026-12-02"
SETTLED = [d for d in DAYS if d <= LAST]
PERIODS = {"design": (SETTLED[0], "2026-08-31"), "forward": ("2026-09-01", LAST),
           "recent63": (SETTLED[-63], LAST)}
for month in ("09", "10", "11", "12"):
    dates = [d for d in SETTLED if d[5:7] == month]
    PERIODS["2026-" + month] = dates[0], dates[-1]
STEP = base.STEP
EPS = loss.EPS


def load_signals():
    keys = ["date", "symbol", "mode"]
    original = pd.read_csv(base.HERE / "sessions.csv")
    warnings = pd.read_csv(loss.HERE / "sessions.csv")
    extra = ["next_date", "terminal_date", "up", "context", "eligible", "floor", "close1",
             "break_when", "line", "warn_at"]
    records = original.merge(warnings[keys + extra], on=keys, validate="one_to_one")
    for col in ("dip_at", "confirmed_at", "warn_at"):
        records[col] = pd.to_datetime(records[col], utc=True)
    return records[records.symbol.isin(["SOXX", "QQQ"])].sort_values(keys)


def closing_case(fetch=False):
    cache = HERE / "cache"
    cache.mkdir(exist_ok=True)
    if fetch:
        headers, pace = base.keys(), base.Pace()
        for size, start in (("5Min", "2026-12-03T09:00:00Z"), ("1Day", "2026-12-02T05:00:00Z")):
            base.download("sip", size, headers, pace, symbols=("MU", "SOXX", "QQQ"), start=start,
                          cutoff=pd.Timestamp("2026-12-03T21:00Z"), destination=cache)
    bars = pd.read_parquet(cache / "sip_5Min.parquet").pivot(index="start", columns="symbol", values="close")
    daily = pd.read_parquet(cache / "sip_1Day.parquet").pivot(index="start", columns="symbol", values="close")
    assert len(daily) == 2 and bars.index[-1] + STEP == CAL.session_close("2026-12-03")
    result = {label: bars.loc[pd.Timestamp("2026-12-03 " + at, tz=base.ET) - STEP].to_dict()
              for label, at in (("prior_bar", "06:15"), ("one_hour", "07:15"), ("at_1000", "10:00"),
                                ("close_bar", "16:00"))}
    result.update(prior_official=daily.iloc[0].to_dict(), official=daily.iloc[1].to_dict())
    return result


def recent_recoveries(example):
    daily = load_signals().query("mode == 'pre' and available and dip_at.notna()").copy()
    end = daily.date == "2026-12-03"
    daily.loc[end, "held_close"] = daily.loc[end, "symbol"].map(example["close_bar"]) >= daily.loc[end, "peak"] - EPS
    counts = {}
    for sym, series in daily.groupby("symbol"):
        counts[sym] = {}
        for key, start, stop in (("nov_early", "2026-11-02", "2026-11-20"), ("latest", "2026-11-23", "2026-12-03")):
            sample = series[series.date.between(start, stop) & series.held_close.notna()]
            counts[sym][key] = dict(dips=len(sample), held=int(sample.held_close.eq(True).sum()))
    return counts


def plot_news_days():
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter

    mu = pd.read_parquet(NEWS / "cache" / "sip_5Min.parquet").set_index("start").close
    prior = pd.concat([mu.rename("MU"), base.read_feed("sip")["SOXX"].close.rename("SOXX")], axis=1)
    latest = pd.read_parquet(HERE / "cache" / "sip_5Min.parquet").pivot(index="start", columns="symbol", values="close")
    ko_font = next((name for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
                    if name in font_manager.get_font_names()), "DejaVu Sans")
    with plt.rc_context({"font.family": ko_font, "axes.unicode_minus": False}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
        episodes = ((prior, "2026-11-24", "06:32:00", "11월 24일 · BNP파리바 하향"),
                    (latest, "2026-12-03", "06:17:54", "12월 3일 · 골드만삭스 상향"))
        for ax, (frame, day, time, title) in zip(axes, episodes):
            start = pd.Timestamp(day + " 04:00", tz=base.ET)
            close = CAL.session_close(day).tz_convert(base.ET)
            wire = pd.Timestamp(day + " " + time, tz=base.ET)
            bars = frame[["MU", "SOXX"]].reindex(pd.date_range(start, close - STEP, freq=STEP))
            bars.index += STEP
            change = 100 * (bars / bars.loc[:wire].iloc[-1] - 1)
            hours = change.index.hour + change.index.minute / 60
            ax.axvspan(4, 9.5, color="#eff3f7")
            ax.axhline(0, color="#667586", linewidth=.85)
            ax.axvline(wire.hour + wire.minute / 60 + wire.second / 3600, color="#825d32", linewidth=1, linestyle="--")
            ax.axvline(9.5, color="#8896a1", linewidth=.85, linestyle=":")
            for sym, color in (("MU", "#175b96"), ("SOXX", "#b14835")):
                ax.plot(hours, change[sym], color=color, label=sym, linewidth=1.65)
            ax.set(xlim=(4, 16), xticks=[4, 6, 9.5, 12, 16], xticklabels=["04:00", "06:00", "09:30", "12:00", "16:00"])
            ax.set_title(title + "  " + time[:5], loc="left", fontsize=12, pad=11)
            ax.grid(axis="y", alpha=.23)
            ax.spines[["top", "right", "left"]].set_visible(False)
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:g}%"))
        axes[0].legend(loc="lower left", frameon=False)
        fig.subplots_adjust(left=.065, right=.98, bottom=.19, top=.78, wspace=.10)
        fig.suptitle("마이크론 투자의견 변경 전후의 5분봉", x=.065, y=.97, ha="left", fontsize=18, fontweight="bold")
        fig.text(.065, .06, "미 동부시각  ·  보도 직전 완료한 5분봉 종가 = 0%  ·  점선은 보도 시각, 음영은 프리장  ·  Alpaca SIP", fontsize=10)
        fig.savefig(HERE / "reaction.png", dpi=150, facecolor="white")
        plt.close(fig)
