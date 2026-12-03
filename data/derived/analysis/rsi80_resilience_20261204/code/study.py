"""RSI 80 돌파 횟수(회복탄력성)와 SOXL·SOXS 급락 대응. 정의와 관문은 ../PREREG.md에 고정돼 있다.

실행: py data/derived/analysis/rsi80_resilience_20261204/code/study.py   (먼저 fetch.py로 1분봉을 받는다)
시각은 모두 뉴욕 벽시계(naive ET)로 다루고, 한국시간 마감만 실제 시간대 변환으로 구한다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from paperlab import config as P  # noqa: E402

CACHE, OUT = HERE.parent / "cache", HERE.parent / "results"
ET, KST = "America/New_York", "Asia/Seoul"
FIRST, LAST = "2026-01-02", "2026-12-02"
DESIGN_END, RECENT = "2026-09-01", "2026-10-01"
TAUS = (1, 3, 40)
WINDOWS = {"데이장": "pre_open", "프리장": "regular", "데이장+프리장": "regular", "전일 주기": "overnight"}
DIPS = (0.03, 0.02, 0.05)
EXITS = ("kst2355", "plus60", "close")
COST, GRACE = 0.0010, pd.Timedelta(minutes=2)
MINUTE = pd.Timedelta(minutes=1)
SHUFFLES = 2000


def load(symbol: str) -> pd.DataFrame:
    """주간거래(BOATS)와 SIP 1분봉을 이어 붙인다. 인덱스는 봉 시작 시각(뉴욕 벽시계)."""
    parts = []
    for feed in ("boats", "sip"):
        frame = pd.read_parquet(CACHE / f"{feed}_1Min.parquet")
        parts.append(frame[frame.symbol == symbol][["start", "open", "close"]])
    data = pd.concat(parts).drop_duplicates("start").sort_values("start")
    data.index = data.pop("start").dt.tz_convert(ET).dt.tz_localize(None)
    return data


def trading_date(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """20:00 ET부터 다음 날 주기로 넘긴다."""
    return (index + pd.Timedelta(hours=4)).normalize()


def rsi_crossings(minutes: pd.DataFrame, tau: int, level: float = 80.0, period: int = 14) -> pd.DatetimeIndex:
    """tau분봉(20:00 ET 기준점) 종가의 와일더 RSI가 level을 아래에서 위로 넘은 봉의 끝 시각."""
    cycle = trading_date(minutes.index) - pd.Timedelta(hours=4)          # 그 주기의 20:00
    offset = ((minutes.index - cycle) / MINUTE).astype(int) // tau
    end = cycle + pd.to_timedelta((offset + 1) * tau, unit="min")
    close = minutes["close"].groupby(end).last()
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    crossed = (rsi >= level) & (rsi.shift(1) < level)
    return crossed.index[crossed.to_numpy()]


def sessions():
    calendar = xcals.get_calendar("XNYS", start="2025-12-01", end="2026-12-31")
    rows = []
    for day in calendar.sessions_in_range("2025-12-15", LAST):
        date = day.tz_localize(None)
        eve = date - pd.Timedelta(days=1) + pd.Timedelta(hours=20)
        close = calendar.session_close(day).tz_convert(ET).tz_localize(None)
        rows.append({
            "date": date, "eve": eve, "pre": date + pd.Timedelta(hours=4),
            "open": date + pd.Timedelta(hours=9, minutes=30), "close": close,
            "cycle_end": date + pd.Timedelta(hours=20),
            "deadline": pd.Timestamp(f"{date.date()} 23:45", tz=KST).tz_convert(ET).tz_localize(None),
            "exit": pd.Timestamp(f"{date.date()} 23:55", tz=KST).tz_convert(ET).tz_localize(None),
        })
    return pd.DataFrame(rows).set_index("date")


def count_table(cross: pd.DatetimeIndex, days: pd.DataFrame) -> pd.DataFrame:
    stamps = np.sort(cross.to_numpy())
    between = lambda a, b: np.searchsorted(stamps, np.datetime64(b), "right") - np.searchsorted(stamps, np.datetime64(a), "right")
    out = pd.DataFrame(index=days.index)
    out["데이장"] = [between(r.eve, r.pre) for r in days.itertuples()]
    out["프리장"] = [between(r.pre, r.open) for r in days.itertuples()]
    out["데이장+프리장"] = out["데이장"] + out["프리장"]
    full = pd.Series([between(r.eve, r.cycle_end) for r in days.itertuples()], index=days.index)
    out["전일 주기"] = full.shift(1)
    return out


def regime(counts: pd.Series, window: int = 20) -> pd.Series:
    """직전 window거래일 중앙값과 비교. 1 = 많다, -1 = 적다(중앙값 미만 또는 0회), 0 = 중립, NaN = 준비 중."""
    median = counts.shift(1).rolling(window).median()
    label = pd.Series(0.0, index=counts.index)
    label[counts > median] = 1.0
    label[(counts < median) | (counts == 0)] = -1.0
    label[median.isna() | counts.isna()] = np.nan
    return label


def first_open(frame: pd.DataFrame, at: pd.Timestamp):
    pos = frame.index.searchsorted(at, "left")
    if pos < len(frame) and frame.index[pos] < at + GRACE:
        return frame.index[pos], float(frame["open"].iloc[pos])
    return None, None


def dip_events(soxl: pd.DataFrame, soxs: pd.DataFrame, days: pd.DataFrame, start_key: str, size: float) -> pd.DataFrame:
    """대응 구간의 첫 급락과, 그때 SOXL·SOXS를 사서 세 가지 방식으로 판 수익."""
    rows = []
    for day in days.itertuples():
        start = {"pre_open": day.pre, "regular": day.open, "overnight": day.eve}[start_key]
        window = soxl.loc[start:day.deadline - MINUTE, "close"]          # 봉 끝이 마감 안
        if window.empty:
            continue
        hit = window.to_numpy() <= window.cummax().to_numpy() * (1 - size)
        if not hit.any():
            continue
        trigger = window.index[int(np.argmax(hit))] + MINUTE              # 급락 봉이 끝난 시각
        row = {"date": day.Index, "trigger": trigger}
        for name, frame in (("soxl", soxl), ("soxs", soxs)):
            entered, entry = first_open(frame, trigger)
            if entered is None or entered >= day.exit:
                continue
            _, at_exit = first_open(frame, day.exit)
            _, at_plus = first_open(frame, min(entered + pd.Timedelta(minutes=60), day.exit))
            regular = frame.loc[max(entered, day.open):day.close - MINUTE, "close"]
            row[f"{name}_kst2355"] = at_exit / entry - 1 if at_exit else np.nan
            row[f"{name}_plus60"] = at_plus / entry - 1 if at_plus else np.nan
            row[f"{name}_close"] = regular.iloc[-1] / entry - 1 if len(regular) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def trades(events: pd.DataFrame, label: pd.Series, exit_key: str, cost: float = COST) -> pd.DataFrame:
    frame = events[[f"soxl_{exit_key}", f"soxs_{exit_key}"]].dropna().copy()
    frame.columns = ["soxl", "soxs"]
    frame["label"] = label.reindex(frame.index)
    frame = frame[frame.index >= FIRST].dropna(subset=["label"])
    frame["ret"] = np.where(frame.label > 0, frame.soxl, np.where(frame.label < 0, frame.soxs, np.nan)) - cost
    return frame


def stats(values: pd.Series) -> dict:
    values = values.dropna()
    if values.empty:
        return {"n": 0, "mean": None, "sum": 0.0, "win": None}
    return {"n": int(len(values)), "mean": float(values.mean()), "sum": float(values.sum()), "win": float((values > 0).mean())}


def period(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "design":
        return frame[frame.index < DESIGN_END]
    if name == "confirm":
        return frame[frame.index >= DESIGN_END]
    if name == "recent":
        return frame[frame.index >= RECENT]
    crash = P.CRASHES[int(name[-1]) - 1]
    return frame[(frame.index > crash["peak"]) & (frame.index <= crash["trough"])]


def shuffle_p(frame: pd.DataFrame, rng: np.random.Generator) -> float:
    confirm = period(frame, "confirm")
    actual = confirm["ret"].sum(skipna=True)
    groups = [g for _, g in confirm.groupby(confirm.index.to_period("M"))]
    better = 0
    for _ in range(SHUFFLES):
        value = 0.0
        for g in groups:
            lab = rng.permutation(g.label.to_numpy())
            value += np.nansum(np.where(lab > 0, g.soxl.to_numpy(), np.where(lab < 0, g.soxs.to_numpy(), np.nan)) - COST)
        better += value >= actual
    return better / SHUFFLES


def assess(name: str, cells: dict, rng) -> dict:
    main = cells[(0.03, "kst2355")]
    out = {"signal": name}
    for key in ("design", "confirm", "recent", "crash1", "crash2", "crash3"):
        part = period(main, key)
        out[key] = stats(part.ret)
        out[f"{key}_long"] = stats(part.soxl - COST)
        out[f"{key}_short"] = stats(part.soxs - COST)
    for key in ("design", "confirm", "recent"):             # 두 다리를 따로(판정 아님)
        part = period(main, key)
        out[f"{key}_high_leg"] = stats(part.soxl[part.label > 0] - COST)
        out[f"{key}_low_leg"] = stats(part.soxs[part.label < 0] - COST)
    out["first_trade"] = str(main.index.min().date()) if len(main) else None
    out["high_days"] = int((main.label > 0).sum())
    out["low_days"] = int((main.label < 0).sum())
    out["neutral_days"] = int((main.label == 0).sum())
    for key in ("design", "confirm"):                       # 가설의 핵심: 급락 뒤 SOXL 수익, 많다 - 적다
        part = period(main, key)
        hi, lo = part.soxl[part.label > 0], part.soxl[part.label < 0]
        out[f"{key}_direction_gap"] = float(hi.mean() - lo.mean()) if len(hi) and len(lo) else None
    recent30 = stats(period(trades_cache[name][(0.03, "kst2355", 0.0030)], "recent").ret)
    out["recent_30bp"] = recent30
    out["shuffle_p"] = shuffle_p(main, rng)
    out["neighbors"] = {f"{dip}|{exit_key}": stats(period(frame, "confirm").ret) | {"design_mean": stats(period(frame, "design").ret)["mean"]}
                        for (dip, exit_key), frame in cells.items()}
    c, d, r = out["confirm"], out["design"], out["recent"]
    positive = lambda s: s["mean"] is not None and s["mean"] > 0
    dip_ok = all(positive(stats(period(cells[(dip, "kst2355")], "confirm").ret)) for dip in (0.02, 0.05))
    out["gates"] = {
        "G1 확인 구간": c["n"] >= 20 and positive(c),
        "G2 고르는 구간": positive(d),
        "G3 대조": positive(c) and c["mean"] > (out["confirm_long"]["mean"] or -9) and c["mean"] > (out["confirm_short"]["mean"] or -9),
        "G4 최근 분기": positive(r) and positive(recent30),
        "G5 섞기": out["shuffle_p"] < 0.10,
        "G6 이웃": dip_ok,
    }
    out["pass"] = all(out["gates"].values())
    return out


trades_cache: dict = {}


def main():
    soxl, soxs = load("SOXL"), load("SOXS")
    days = sessions()
    events = {(start, dip): dip_events(soxl, soxs, days, start, dip) for start in set(WINDOWS.values()) for dip in DIPS}
    labels, counts_summary = {}, {}
    for tau in TAUS:
        table = count_table(rsi_crossings(soxl, tau), days)
        for window in WINDOWS:
            name = f"{tau}분봉·{window}"
            labels[name] = regime(table[window])
            year = table.loc[FIRST:, window]
            counts_summary[name] = {"mean": float(year.mean()), "median": float(year.median()), "max": float(year.max()),
                                    "zero_share": float((year == 0).mean())}
    for tau in TAUS:                                   # 2차: 전날까지 직전 L거래일의 데이장+프리장 횟수 합
        daily = count_table(rsi_crossings(soxl, tau), days)["데이장+프리장"]
        for span in (5, 10, 20):
            name = f"{tau}분봉·최근{span}일"
            total = daily.shift(1).rolling(span).sum()
            labels[name] = regime(total, 40)
            year = total.loc[FIRST:]
            counts_summary[name] = {"mean": float(year.mean()), "median": float(year.median()), "max": float(year.max()),
                                    "zero_share": float((year == 0).mean())}
    rng = np.random.default_rng(20261204)
    rows = []
    for name, label in labels.items():
        start = WINDOWS.get(name.split("·", 1)[1], "overnight")
        cells = {(dip, exit_key): trades(events[(start, dip)], label, exit_key) for dip in DIPS for exit_key in EXITS}
        trades_cache[name] = {(0.03, "kst2355", 0.0030): trades(events[(start, 0.03)], label, "kst2355", 0.0030)}
        rows.append(assess(name, cells, rng) | {"counts": counts_summary[name]})
        trades_cache[name]["main"] = cells[(0.03, "kst2355")]

    # 이동 전방: 매달 초 직전 3개월 거래당 평균이 가장 높은 신호를 그 달에 쓴다(1차 12개 안에서)
    forward = []
    for month in pd.period_range("2026-04", "2026-12", freq="M"):
        best, best_mean = None, -np.inf
        for name in [n for n in labels if "최근" not in n]:
            past = trades_cache[name]["main"]
            past = past[(past.index.to_period("M") >= month - 3) & (past.index.to_period("M") < month)].ret.dropna()
            if len(past) >= 5 and past.mean() > best_mean:
                best, best_mean = name, past.mean()
        if best is None:
            continue
        now = trades_cache[best]["main"]
        now = now[now.index.to_period("M") == month].ret.dropna()
        forward.append({"month": str(month), "picked": best, "past_mean": float(best_mean), "n": int(len(now)), "sum": float(now.sum())})

    dip_days = {f"{start}|{dip}": int((events[(start, dip)].index >= FIRST).sum()) for (start, dip) in events}
    OUT.mkdir(exist_ok=True)
    payload = {"first": FIRST, "last": LAST, "cost_round_trip": COST, "signals": rows, "forward": forward, "dip_days": dip_days}
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for name in labels:
        trades_cache[name]["main"].assign(signal=name).to_csv(OUT / f"trades_{name.replace('·', '_').replace('+', '_').replace(' ', '')}.csv", encoding="utf-8-sig")

    pct = lambda v: "   —  " if v is None else f"{v * 100:+.2f}%"
    print("급락일 수(대응 구간 시작|낙폭):", dip_days)
    for r in rows:
        g = "".join("○" if v else "×" for v in r["gates"].values())
        print(f"{r['signal']:<16} 횟수 평균 {r['counts']['mean']:5.1f} | 많다 {r['high_days']:>3} 적다 {r['low_days']:>3} | "
              f"고르기 {r['design']['n']:>3}건 {pct(r['design']['mean'])} | 확인 {r['confirm']['n']:>3}건 {pct(r['confirm']['mean'])} "
              f"(무조건 롱 {pct(r['confirm_long']['mean'])} 숏 {pct(r['confirm_short']['mean'])}) | 최근 {r['recent']['n']:>2}건 {pct(r['recent']['mean'])} | "
              f"방향차 {pct(r['design_direction_gap'])}/{pct(r['confirm_direction_gap'])} | p {r['shuffle_p']:.2f} | {g} {'통과' if r['pass'] else ''}")
    print("두 다리(거래당 평균, 고르기/확인/최근): 많다→SOXL | 적다→SOXS")
    for r in rows:
        leg = lambda k: "/".join(f"{pct(r[f'{p}_{k}']['mean'])}({r[f'{p}_{k}']['n']})" for p in ("design", "confirm", "recent"))
        print(f"{r['signal']:<16} {leg('high_leg')} | {leg('low_leg')} | 첫 거래 {r['first_trade']}")
    total = sum(f["sum"] for f in forward)
    print("이동 전방:", "; ".join(f"{f['month'][5:]}월 {f['picked']} {f['n']}건 {f['sum'] * 100:+.1f}%" for f in forward), f"| 합 {total * 100:+.1f}%")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
