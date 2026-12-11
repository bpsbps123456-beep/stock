"""Reproduce the SOXL/SOXX EMA family. Run this file or a candidate's run.py."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
import sys

import exchange_calendars as xc
import numpy as np
import pandas as pd

CANDS = Path(__file__).resolve().parents[2]
ANALYSIS = CANDS.parents[1]
ROOT = ANALYSIS.parents[2]
LINES = ANALYSIS / "soxl_escape_20261120" / "lines"
EXIT40 = ANALYSIS / "exit40_20261122"
BROAD = ANALYSIS / "exit_broad_20261123"
SHARED = ANALYSIS / "soxs_minute_run_20261211"
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(LINES / "code"), str(BROAD / "code")]

from gbrc import manifest
import engine as original
import broad


JAN = "2026-01-01"
JUL = "2026-07-01"
OCT = "2026-10-01"
END = "2026-12-09"
KST = "Asia/Seoul"
RTH_EXEC = "정규장 시가 22:30/23:30 KST. 확정 신호를 개장 전에 확인한다."
STOP_EXEC = " 전날 확정한 정규장 손절을 미리 걸어 수면 중 체결할 수 있다."
COLS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass(frozen=True)
class Candidate:
    id: str
    family: str
    symbol: str
    source: Path
    rule: str
    axes: dict
    baseline: dict
    kst: str

    def grid(self):
        return [dict(zip(self.axes, values)) for values in product(*self.axes.values())]


TOUCH40 = (
    "전일 마지막 정규장 40분봉의 EMA100을 그날 손절선으로 고정한다. "
    "마지막 40분봉 종가가 EMA100 위면 다음 정규장 시가에 진입한다."
)
GRID40 = {"ema": (60, 80, 100, 120, 140), "stop_rms": (0, 0.75)}
CANDIDATES = [
    Candidate("soxl-rth40-ema100-touch", "touch40", "SOXL", EXIT40,
              TOUCH40 + " 진입 후 다음 1분부터 손절하고 40분봉 안에서는 한 번 전환한다.",
              GRID40, {"ema": 100, "stop_rms": 0}, RTH_EXEC + STOP_EXEC),
    Candidate("soxx-rth40-ema100-touch", "broad40", "SOXX", BROAD,
              TOUCH40 + " 원 광역 엔진대로 진입일 개장 분에도 손절할 수 있으며 손절일 종가 신호는 건너뛴다.",
              GRID40, {"ema": 100, "stop_rms": 0}, RTH_EXEC + STOP_EXEC
              + " 매수와 손절을 같은 개장 분에 실행하는 연계 주문 가능 여부는 확인되지 않았다."),
    Candidate("soxl-ema3-15-touch", "touch_daily", "SOXL", LINES,
              "일봉 종가가 EMA3·15의 위쪽 선보다 높으면 다음 정규장 시가에 진입한다. "
              "전일의 아래쪽 선에 장중 닿으면 손절한다. 진입 분은 손절에서 빼고 손절일에 재진입 신호를 잡지 않는다.",
              {"fast": (3, 5, 8), "slow": (10, 15, 20)}, {"fast": 3, "slow": 15}, RTH_EXEC + STOP_EXEC),
    Candidate("soxl-ema10-20-close", "close_daily", "SOXL", ANALYSIS / "soxl_escape_20261120",
              "정규장 일봉 종가가 EMA10·20의 아래쪽 선보다 낮으면 다음 정규장 시가에 청산한다. "
              "위쪽 선보다 높으면 다음 정규장 시가에 진입한다. 두 선 사이는 보유 상태를 유지한다.",
              {"fast": (8, 10, 12), "slow": (15, 20, 25)}, {"fast": 10, "slow": 20}, RTH_EXEC),
    Candidate("soxl-ext5-ema200-band2", "close_ext", "SOXL", LINES,
              "04:00~20:00 ET 연장 포함 5분봉 종가와 EMA200 ±2%를 비교한다. "
              "하단보다 낮으면 청산, 상단보다 높으면 진입한다. 원래 시간 제한을 충족한 신호를 다음 1분 시가에 체결한다.",
              {"ema": (150, 200, 250), "band": (0.01, 0.02, 0.03)}, {"ema": 200, "band": 0.02},
              "완성봉과 다음 관측 1분 시가 모두 ET 07:00 이후, KST 08:00~24:00. "
              "해당 시가에 체결 가능한 프리장 주문을 가정한다."),
]


def rel(path):
    return path.relative_to(ROOT).as_posix()


def inputs(c):
    primary = SHARED / "cache" / f"m1_{c.symbol}.parquet"
    if c.family == "broad40":
        return primary, BROAD / "cache/10m/SOXX.parquet", BROAD / "results/broad_per_symbol.csv"
    reference = {
        "touch40": EXIT40 / "results/grid40.csv",
        "touch_daily": LINES / "results/responsive.json",
        "close_daily": LINES / "results/responsive.json",
        "close_ext": LINES / "results/fast_check2.json",
    }[c.family]
    return primary, LINES / "cache/SOXL_1m.parquet", reference


def load_main(primary):
    raw = pd.read_parquet(primary)
    data = raw.loc[raw.feed == "sip"].set_index("start").rename(columns=str.capitalize)[COLS]
    data.index = data.index.tz_convert(original.ET).as_unit("ns")
    data = data.sort_index()
    minute = data.index.hour * 60 + data.index.minute
    data = data[(minute >= 240) & (minute < 1200)].copy()
    assert data.index.is_unique and data.index[-1] == pd.Timestamp(f"{END} 19:59", tz=original.ET)
    schedule = xc.get_calendar("XNYS").schedule.loc["2025-01-02":END]
    dates = data.index.tz_localize(None).normalize()
    opens = schedule.open.reindex(dates)
    closes = schedule.close.reindex(dates)
    now = data.index.tz_convert("UTC")
    data["reg"] = (now >= opens.array) & (now < closes.array)
    data["date"] = dates
    data["mod"] = data.index.hour * 60 + data.index.minute
    reg = data[data.reg]
    counts = reg.groupby("date").size()
    expected = (schedule["close"] - schedule["open"]).dt.total_seconds().div(60)
    missing = expected - counts.reindex(expected.index, fill_value=0)
    short = expected[expected < 390]
    return data, {
        "first_et": data.index[0].isoformat(),
        "last_et": data.index[-1].isoformat(),
        "in_scope_sip_rows": len(data),
        "regular_minutes_missing": int(missing.sum()),
        "regular_minutes_missing_2026": int(missing.loc[JAN:].sum()),
        "regular_minutes_missing_jul_onward": int(missing.loc[JUL:].sum()),
        "regular_minutes_missing_days_jul_onward": {
            str(d.date()): int(n) for d, n in missing.loc[JUL:].items() if n
        },
        "half_days": [str(d.date()) for d in short.index if d.year == 2026],
    }


def activate(c, data=None):
    original._C.clear()
    if data is not None:
        original._C["1m", c.symbol] = data
    original.use(c.symbol)
    return original.load(c.symbol)


def clock_gate(index):
    return ((index.hour * 60 + index.minute) >= 420) & (index.tz_convert(KST).hour >= 8)


def signal_bars(c):
    if c.family in ("touch40", "broad40"):
        return original.bars(c.symbol, 40, "reg")
    if c.family == "close_ext":
        return original.bars(c.symbol, 5, "ext")
    return original.bars(c.symbol, "D", "reg")


def levels(c, cfg, bars):
    close = bars.Close
    if c.family in ("touch40", "broad40"):
        upper = original.ema(close, cfg["ema"])
        rms = ((close - upper).pow(2).rolling(cfg["ema"]).mean()).pow(0.5)
        return (upper - cfg["stop_rms"] * rms), upper
    if c.family == "close_ext":
        avg = original.ema(close, cfg["ema"])
        return avg * (1 - cfg["band"]), avg * (1 + cfg["band"])
    fast, slow = (original.ema(close, cfg[term]) for term in ("fast", "slow"))
    return np.minimum(fast, slow), np.maximum(fast, slow)


def minute_path(c, cfg, data, start=None, legacy=False):
    bars = signal_bars(c)
    lower, upper = levels(c, cfg, bars)
    enter = bars.Close > upper
    args = {}
    session = "reg"
    if c.family == "touch40":
        last = bars.date.ne(bars.date.shift(-1))
        args["exit_touch"] = lower.where(last).ffill().shift()
        enter &= last
    elif c.family == "touch_daily":
        args["exit_touch"] = lower.shift()
    else:
        args["exit_close"] = bars.Close < lower
    at_end = pd.DatetimeIndex(bars.end)
    if c.family == "close_ext":
        session = "ext"
        gate = clock_gate(at_end)
        if not legacy:
            fills = data.index.searchsorted(at_end)
            gate &= (fills < len(data)) & clock_gate(data.index[np.minimum(fills, len(data) - 1)])
        enter &= gate
        args["exit_close"] &= gate
    if start is not None:
        session_index = data.index if session == "ext" else data.index[data.reg]
        fills = session_index.searchsorted(at_end)
        fill_floor = session_index.searchsorted(pd.Timestamp(start, tz=original.ET))
        enter &= fills >= fill_floor
    return original.simulate(bars, entry_close=enter, exec_sess=session, start_in=legacy, **args)


def broad_events(c, cfg, data, start):
    """Replay broad.py's one-decision-per-session state and its daily-open gap price."""
    bars = signal_bars(c)
    lower, upper = levels(c, cfg, bars)
    last = bars.date.ne(bars.date.shift(-1))
    stop = lower[last].shift().to_numpy()
    buy = (bars.Close > upper)[last].shift(fill_value=False).to_numpy(copy=True)
    reg_positions = np.flatnonzero(data.reg)
    reg_dates = data.date.to_numpy()[reg_positions]
    cuts = np.r_[0, np.flatnonzero(reg_dates[1:] != reg_dates[:-1]) + 1, len(reg_dates)]
    op, lo = (data[column].to_numpy() for column in ("Open", "Low"))
    in_position = False
    events = []
    assert np.array_equal(reg_dates[cuts[:-1]], bars.date[last].to_numpy())
    for k in range(len(cuts) - 1):
        a, z = cuts[k:k + 2]
        if reg_dates[a] < np.datetime64(start):
            continue
        first = reg_positions[a]
        if not in_position and buy[k]:
            in_position = True
            events.append((int(first), True, float(op[first])))
        if in_position:
            ix = reg_positions[a:z]
            hit = ix[lo[ix] <= stop[k]]
            if hit.size:
                events.append((int(hit[0]), False, float(min(op[first], stop[k]))))
                in_position = False
                # A stop consumes the day's decision even if its final close is above the EMA.
                if k + 1 < len(buy):
                    buy[k + 1] = False
    return events


def fills_from_path(data, path):
    pos, correction, changes = path
    opens = data.Open.to_numpy()
    return [(int(j), bool(pos[j]), float(opens[j] * np.exp(correction[j]))) for j in changes]


def growth(returns):
    return float(np.prod(1 + np.asarray(returns)) - 1)


def drawdown(equity):
    equity = np.r_[1.0, equity]
    return float(np.min(equity / np.maximum.accumulate(equity) - 1))


class Replay:
    def __init__(self, c, data):
        self.c, self.data = c, data
        self.dates = data.date.to_numpy()
        marks = np.arange(len(data)) if c.family == "close_ext" else np.flatnonzero(data.reg)
        last = np.r_[self.dates[marks][1:] != self.dates[marks][:-1], True]
        self.marks = marks[last]
        self.close = data.Close.to_numpy()
        self.cache = {}

    def events(self, cfg, start):
        key = (tuple(cfg.items()), start)
        if key not in self.cache:
            if self.c.family == "broad40":
                events = broad_events(self.c, cfg, self.data, start)
            else:
                events = fills_from_path(self.data, minute_path(self.c, cfg, self.data, start))
            for k, (j, buy, price) in enumerate(events):
                assert buy == (k % 2 == 0) and price > 0 and self.dates[j] >= np.datetime64(start)
                if k:
                    assert j >= events[k - 1][0]
            if self.c.family == "close_ext" and events:
                assert clock_gate(self.data.index[[e[0] for e in events]]).all()
            self.cache[key] = events
        return self.cache[key]

    def score(self, cfg, start, end, detail=False):
        events = self.events(cfg, start)
        a, z = map(np.datetime64, (start, end))
        events = [e for e in events if self.dates[e[0]] <= z]
        pairs = list(zip(events[::2], events[1::2]))
        rr = np.array([sell[2] / buy[2] - 1 for buy, sell in pairs])
        gains = np.sort(rr[rr > 0])[-3:]
        equity = np.cumprod(1 + rr)
        cash, shares = 1.0, 0.0
        it = iter(events)
        event = next(it, None)
        marks = self.marks[(self.dates[self.marks] >= a) & (self.dates[self.marks] <= z)]
        nav = []
        for j in marks:
            while event is not None and event[0] <= j:
                _, buy, price = event
                if buy:
                    shares, cash = cash / price, 0.0
                else:
                    cash, shares = shares * price, 0.0
                event = next(it, None)
            nav.append(cash + shares * self.close[j])
        worst = self.trade(*pairs[int(rr.argmin())]) if len(rr) else None
        cum = growth(rr)
        if not (len(events) % 2):
            assert np.isclose(nav[-1] - 1, cum, atol=1e-12, rtol=1e-12)
        metrics = {
            "trades": len(rr), "cum": cum, "mdd": drawdown(equity),
            "mtm_cum": float(nav[-1] - 1), "mtm_mdd": drawdown(nav),
            "win": float((rr > 0).mean()) if len(rr) else None,
            "mean": float(rr.mean()) if len(rr) else None,
            "std": float(rr.std(ddof=1)) if len(rr) > 1 else None,
            "worst_trade": worst, "cum_ex_top3": float((1 + cum) / np.prod(1 + gains) - 1),
            "cum_after_per_side_0_001": float((1 + cum) * (0.999 / 1.001) ** len(rr) - 1),
            "cum_after_per_side_0_0025": float((1 + cum) * (0.9975 / 1.0025) ** len(rr) - 1),
            "open_at_end": self.open_record(events, marks[-1]),
            "same_minute_round_trips": sum(buy[0] == sell[0] for buy, sell in pairs),
        }
        if detail:
            months = pd.period_range(start, end, freq="M").astype(str)
            closed = {m: [] for m in months}
            marks_by_month = {m: [] for m in months}
            for buy, sell in pairs:
                closed[str(self.dates[sell[0]])[:7]].append(sell[2] / buy[2] - 1)
            for j, value in zip(marks, nav):
                marks_by_month[str(self.dates[j])[:7]].append(value)
            prev = 1.0
            monthly = {}
            for m in months:
                last = marks_by_month[m][-1]
                monthly[m] = {"trades": len(closed[m]), "cum": growth(closed[m]), "mtm_cum": last / prev - 1}
                prev = last
            assert np.isclose(growth([x["cum"] for x in monthly.values()]), cum)
            assert np.isclose(growth([x["mtm_cum"] for x in monthly.values()]), metrics["mtm_cum"])
            metrics["periods"] = {name: aggregate_months(monthly, names) for name, names in PERIODS.items()}
            metrics["monthly"] = monthly
            metrics["ledger"] = [self.trade(buy, sell) for buy, sell in pairs]
        return metrics

    def trade(self, buy, sell):
        return {"entry_et": self.data.index[buy[0]].isoformat(), "entry_price": buy[2],
                "exit_et": self.data.index[sell[0]].isoformat(), "exit_price": sell[2],
                "ret": sell[2] / buy[2] - 1}

    def open_record(self, events, mark):
        if len(events) % 2 == 0:
            return None
        j, _, price = events[-1]
        return {"entry_et": self.data.index[j].isoformat(), "entry_price": price,
                "mark_et": self.data.index[mark].isoformat(), "mark_price": float(self.close[mark]),
                "mtm_ret": float(self.close[mark] / price - 1)}


PERIODS = {"h1": [f"2026-{m:02d}" for m in range(1, 7)],
           "q3": [f"2026-{m:02d}" for m in range(7, 10)],
           "q4": [f"2026-{m:02d}" for m in range(10, 13)]}


def aggregate_months(monthly, names):
    rows = [monthly[k] for k in names if k in monthly]
    return {"trades": sum(r["trades"] for r in rows), "cum": growth([r["cum"] for r in rows]),
            "mtm_cum": growth([r["mtm_cum"] for r in rows])}


def legacy_audit(c, reference):
    if c.family == "broad40":
        data = broad.load(c.symbol)
        rule = broad.RULES["⑫ 40분봉 EMA100 닿으면"]
        path = broad.simulate(data, *broad.lines(data, rule))
        table = pd.read_csv(reference)
        expected = table[(table.sym == c.symbol) & (table.rule == "⑫ 40분봉 EMA100 닿으면")].iloc[0]
        return audit_windows(broad.WIN, ("Y26", "Q", "CONF"),
                             lambda key: broad.evaluate(data, *path, broad.WIN[key]),
                             lambda key: expected[f"{key}|ret%"], "정규장 10분 원자료, 일별 시가 평가, 편도 로그비용 0.1%")
    data = activate(c)
    path = minute_path(c, c.baseline, data, legacy=True)
    if c.family == "close_ext":
        rows = read_json(reference)
        expected = next(r for r in rows if r["name"] == "5분 EMA200 ±2% · 07시 이후 + 한국 08~24시만")
        return audit_windows(original.WINDOWS, ("SEL", "CONF"), lambda key: fast_legacy_score(data, path, key),
                             lambda key: expected[key]["ret_net%"], "정규장 편도 0.05%·연장 0.3% 로그비용, 신호 시각으로 시간 제한")
    end = "2026-11-20" if c.family == "touch40" else "2026-11-19"
    windows = {"Y26": ("2026-01-02", end), "Q": ("2026-08-20", end), "CONF": ("2026-10-15", end)}
    if c.family == "touch40":
        table = pd.read_csv(reference)
        row = table[(table.sym == c.symbol) & (table.i.astype(str) == "113")].iloc[0]
        expected = {key: row[f"{key}|ret%"] for key in windows}
    else:
        rows = read_json(reference)["all"]
        mode = "touch" if c.family == "touch_daily" else "close"
        cfg = {"kind": "band", "a": c.baseline["fast"], "b": c.baseline["slow"], "mode": mode}
        row = next(r for r in rows if r["cfg"] == cfg)
        expected = {key: row[key]["ret%"] for key in windows}
    return audit_windows(windows, tuple(windows), lambda key: original.evaluate(*path, windows[key], 0.001),
                         expected.__getitem__, "SIP 원심사 1분 시가 평가, 편도 로그비용 0.1%, 구간 전 보유 상태 계승")


def fast_legacy_score(data, path, key):
    pos, corr, sw = path
    a, z = original._win(key)
    inc = (pos * original._base()["r"] + corr)[a:z].copy()
    ix = sw[(sw >= a) & (sw < z)]
    inc[ix - a] -= np.where(data.reg.to_numpy()[ix], 0.0005, 0.003)
    return {"ret%": round(100 * float(np.expm1(inc.sum())), 2)}


def audit_windows(windows, keys, score, expected, method):
    results = {}
    for key in keys:
        seen = score(key)
        actual = float(seen["ret%"]) / 100
        saved = float(expected(key)) / 100
        assert np.isclose(actual, saved, atol=0.00011, rtol=0), (key, actual, saved)
        results[key] = {"window": list(windows[key]), "saved": saved, "reproduced": actual,
                        "mdd": seen.get("mdd%", 0) / 100 if "mdd%" in seen else None,
                        "state_changes": seen.get("switches", seen.get("sw"))}
    return {"method": method, "windows": results}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def concise(r):
    return {k: r[k] for k in ("trades", "cum", "mdd", "mtm_cum", "mtm_mdd", "open_at_end")}


def winners(rows, key):
    eligible = [(cfg, r) for cfg, r in rows if key(r) is not None]
    if not eligible:
        return []
    best = max(key(r) for _, r in eligible)
    return [(cfg, r) for cfg, r in eligible if np.isclose(best, key(r), atol=1e-12, rtol=1e-12)]


def tie_stats(metrics):
    cols = ("cum", "mdd", "mtm_cum", "mtm_mdd")
    return {"mean": {col: float(np.mean([m[col] for m in metrics])) for col in cols},
            "worst": {col: min(m[col] for m in metrics) for col in cols}}


def describe_winners(rows, key):
    ties = winners(rows, key)
    if not ties:
        return None
    points = [dict(config=cfg, score=key(m), metrics=m) for cfg, m in ties]
    return {"config": points[0]["config"], "score": points[0]["score"], "metrics": points[0]["metrics"],
            "ties": [dict(config=p["config"], score=p["score"], metrics=concise(p["metrics"])) for p in points],
            "tie_stats": tie_stats([m for _, m in ties])}


def raw_score(m):
    return m["cum"] if m["trades"] else None


def adjusted_score(m):
    if m["trades"] >= 15 and m["mdd"] < -1e-12:
        return m["cum"] / abs(m["mdd"])
    return None


def forward(replay, grid, train_start, train_end, test_start, test_end):
    train = [(cfg, replay.score(cfg, train_start, train_end)) for cfg in grid]
    picked = winners(train, raw_score)
    tests = [(cfg, m, replay.score(cfg, test_start, test_end)) for cfg, m in picked]
    return {"train_window": [train_start, train_end], "test_window": [test_start, test_end],
            "winners": [{"config": cfg, "train": concise(m), "test": concise(t)} for cfg, m, t in tests],
            "test_tie_stats": tie_stats([t for _, _, t in tests]) if tests else None}


def monthly_forward(replay, grid):
    out = {}
    for m in pd.period_range("2026-07", "2026-12", freq="M"):
        train_start = str((m - 2).start_time.date())
        train_end = str((m - 1).end_time.date())
        test_start = str(m.start_time.date())
        test_end = min(str(m.end_time.date()), END)
        out[str(m)] = forward(replay, grid, train_start, train_end, test_start, test_end)
    stats = [row["test_tie_stats"] for row in out.values() if row["test_tie_stats"]]
    return {"months": out, "mean_tied_paths_cum": growth([s["mean"]["cum"] for s in stats]),
            "worst_tied_paths_cum": growth([s["worst"]["cum"] for s in stats]),
            "mean_tied_paths_mtm_cum": growth([s["mean"]["mtm_cum"] for s in stats]),
            "worst_tied_paths_mtm_cum": growth([s["worst"]["mtm_cum"] for s in stats])}


def run(c):
    folder = CANDS / c.id
    primary, _, reference = inputs(c)
    mf = folder / "inputs_manifest.json"
    if mf.exists():
        verified = manifest.verify(mf)
        assert {e["path"] for e in verified["files"]} == {rel(p) for p in inputs(c)}
    else:
        verified = manifest.write(mf, inputs(c), "Alpaca 분할조정 SIP, 원 발표 결과 대조")
    parity = legacy_audit(c, reference)
    print(c.id, "원 발표 일치", {k: v["reproduced"] for k, v in parity["windows"].items()}, flush=True)
    data, coverage = load_main(primary)
    replay = Replay(c, activate(c, data))
    half = replay.score(c.baseline, JUL, END, detail=True)
    start = JAN if half["trades"] < 15 else JUL
    baseline = half if start == JUL else replay.score(c.baseline, JAN, END, detail=True)
    grid = c.grid()
    assert c.baseline in grid and len(grid) <= 100
    rows = [(cfg, replay.score(cfg, start, END, detail=True)) for cfg in grid]
    max_point = describe_winners(rows, raw_score)
    vol_best = describe_winners(rows, adjusted_score)
    no_losses = [{"config": cfg, "trades": m["trades"], "cum": m["cum"], "mtm_mdd": m["mtm_mdd"]}
                 for cfg, m in rows if m["trades"] and abs(m["mdd"]) <= 1e-12]
    as_of = forward(replay, grid, JUL, "2026-09-29", OCT, END)
    fwd = as_of["test_tie_stats"]["worst"]["cum"] if as_of["test_tie_stats"] else None
    q3, q4 = (baseline["periods"][key]["cum"] for key in ("q3", "q4"))
    promising = baseline["trades"] >= 15 and min(baseline["cum"], q3, q4) > 0 and fwd is not None and fwd > 0
    h1 = replay.score(c.baseline, JAN, "2026-06-30")
    fresh_q4 = replay.score(c.baseline, OCT, END)
    notes = [
        "모든 독립 평가 창은 현금 시작이다. 선은 이전 시세로 예열하며 RTH는 전일 확정 신호의 개장 진입을 허용한다.",
        "표의 누적·낙폭·거래 통계는 실제 왕복 청산 순서 기준이다. 미청산은 거래 수·실현 수익에서 제외하고 일별 종가 평가에만 포함한다.",
        "달·분기 실현 손익은 청산일 ET로 배정하며 경계에서 보유를 자르지 않는다. Q4 전방은 10/1부터 현금으로 별도 재생한다.",
        "월별 이동은 직전 2개월의 완료 왕복으로 선정하고 다음 달을 현금으로 재생한 독립 검증이다. 공개 수익은 월별 실현 수익을 연결한다.",
        "낙폭 0은 거래 종결 기준이다. 보유 중 일별 평가 손실은 발생할 수 있다. 변동성 조정 순위는 거래 15회 이상·실현 낙폭 음수만 쓴다.",
        "큰 거래 3회 제외는 양의 회차 수익 상위 최대 3회를 뺀 복리다. 표준편차는 표본 기준이다. 비용 민감도는 진입·청산 양쪽에 적용한다.",
        "원 발표 대조는 원 캐시·구간·비용·평가 방식으로 보존했다. 본 시험은 새 SIP 자료, 실제 XNYS 단축장, 비용 0%, 독립 창과 청산 회계로 계산한다.",
        "9/30 전에 끝난 거래는 미국 날짜 9/29까지 완료한 왕복으로 해석했다. 훈련 수익 동률은 모든 설정을 뒤 구간에서 비교하고 promising에 최악값을 쓴다.",
    ]
    if c.family in ("touch40", "touch_daily", "broad40"):
        gap = "당일 개장 시가(광역 원연구 방식)" if c.family == "broad40" else "손절이 처음 관측된 1분 시가"
        notes.append(f"정규장 손절가는 미리 확정된 선과 {gap} 중 낮은 가격으로 근사한다.")
    if coverage["regular_minutes_missing_jul_onward"]:
        notes.append("표에 없는 정규장 1분 칸은 보간 없이 관측된 SIP 봉으로만 판단한다.")
    if start == JAN:
        notes.append(f"7월 이후 원 규칙 완료 왕복이 {half['trades']}회로 15회 미만이라 2026 전체를 본 구간으로 평가했다.")
    result = {
        "id": c.id, "source_folder": rel(c.source), "rule": c.rule,
        "window": {"start": start, "end": END, "timezone": original.ET, "cost_per_side": 0},
        "baseline_rule_metrics": baseline, "max_point": max_point, "vol_adjusted_best": vol_best,
        "forward": {"q3_to_q4": as_of, "rolling_2_month": monthly_forward(replay, grid)},
        "monthly": baseline["monthly"], "configs_tested": len(grid), "overfit_line": None,
        "data_inputs": {"manifest": rel(mf), "sha12": manifest.sha12(verified), "coverage": coverage},
        "implementable_kst": c.kst, "tradingview_ready": True, "notes": notes,
        "baseline_config": c.baseline, "grid": c.axes,
        "tested": [{"config": cfg, "metrics": concise(m), "periods": m["periods"]} for cfg, m in rows],
        "zero_trade_mdd_configs": no_losses,
        "legacy_audit": parity, "h1_auxiliary": concise(h1), "jul_to_end": concise(half),
        "baseline_q4_fresh_cash": concise(fresh_q4), "promising": promising,
    }
    write_json(folder / "results/result.json", result)
    write_card(folder, c, result)
    return {
        "id": c.id, "window": result["window"], "trades": baseline["trades"], "cum": baseline["cum"],
        "mdd": baseline["mdd"], "mtm_mdd": baseline["mtm_mdd"], "q3": q3, "q4": q4,
        "forward_q4": fwd, "promising": promising, "jul_to_end": concise(half),
        "q4_fresh_cash": fresh_q4["cum"], "q4_mtm": baseline["periods"]["q4"]["mtm_cum"],
        "max_point": summary_point(max_point), "vol_adjusted_best": summary_point(vol_best),
        "result": rel(folder / "results/result.json"),
    }


def summary_point(point):
    if point is None:
        return None
    return {"config": point["config"], "score": point["score"], **concise(point["metrics"])}


def pct(x):
    return "—" if x is None else f"{x:+.2%}"


def config_label(cfg):
    if "stop_rms" in cfg:
        return f"EMA{cfg['ema']} · 손절 여유 {cfg['stop_rms']} RMS"
    if "band" in cfg:
        return f"EMA{cfg['ema']} · ±{cfg['band']:.0%}"
    return f"EMA{cfg['fast']}·{cfg['slow']}"


def write_card(folder, c, r):
    path = folder / "card.md"
    old = path.read_text(encoding="utf-8")
    grid = next(line for line in old.splitlines() if line.startswith("격자 사전등록"))
    base = r["baseline_rule_metrics"]
    label = "재검토 기준 충족" if r["promising"] else "재검토 기준 미충족"
    w = r["window"]
    lines = [
        f"**{label} · 원 규칙 {base['trades']}회, 실현 {pct(base['cum'])}, 실현 최대 낙폭 {pct(base['mdd'])}.**",
        grid, f"입력 SHA-256 `{r['data_inputs']['sha12']}` · 본 구간 {w['start']}~{w['end']} ET · 비용 0%.",
        "",
        "| 규칙 | 왕복 | 실현 누적 | 실현 낙폭 | 일별 평가 낙폭 | 7~9월 | 10~12월 | 승률 | 거래당 평균 / 표준편차 | 최악 거래 | 큰 3회 제외 | 편도 0.1% / 0.25% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for label, chosen in (("원 규칙", {"metrics": base, "config": c.baseline}),
                          ("원수익 1위", r["max_point"]), ("변동성 조정 1위", r["vol_adjusted_best"])):
        if chosen is None:
            lines.append(f"| {label} · 자격 설정 없음 | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        m, cfg = chosen["metrics"], chosen["config"]
        worst = m["worst_trade"]["ret"] if m["worst_trade"] else None
        lines.append(f"| {label} · {config_label(cfg)} | {m['trades']} | {pct(m['cum'])} | "
                     f"{pct(m['mdd'])} | {pct(m['mtm_mdd'])} | {pct(m['periods']['q3']['cum'])} | "
                     f"{pct(m['periods']['q4']['cum'])} | {pct(m['win'])} | "
                     f"{pct(m['mean'])} / {pct(m['std'])} | {pct(worst)} | {pct(m['cum_ex_top3'])} | "
                     f"{pct(m['cum_after_per_side_0_001'])} / {pct(m['cum_after_per_side_0_0025'])} |")
    f = r["forward"]["q3_to_q4"]
    f_label = " · ".join(config_label(row["config"]) for row in f["winners"])
    f_value = f["test_tie_stats"]["worst"]["cum"] if f["test_tie_stats"] else None
    f_avg = f["test_tie_stats"]["mean"]["cum"] if f["test_tie_stats"] else None
    rolls = r["forward"]["rolling_2_month"]
    periods = {"Y26": "2026 전체", "Q": "당시 최근 3개월", "CONF": "당시 확인 구간", "SEL": "당시 선정 구간"}
    benchmark = ", ".join(f"{periods[k]} {pct(v['reproduced'])}" for k, v in r["legacy_audit"]["windows"].items())
    zero = ", ".join(config_label(row["config"]) for row in r["zero_trade_mdd_configs"]) or "없음"
    ties = " ".join(
        f"{title} 동률 {len(p['ties'])}개 실현 평균 {pct(p['tie_stats']['mean']['cum'])}, 최악 {pct(p['tie_stats']['worst']['cum'])}."
        for title, p in (("원수익", r["max_point"]), ("변동성 조정", r["vol_adjusted_best"])) if p and len(p["ties"]) > 1
    )
    fallback = f" 7월 이후 {r['jul_to_end']['trades']}회여서 연초부터 평가했다." if w["start"] == JAN else ""
    missing = r["data_inputs"]["coverage"]["regular_minutes_missing_jul_onward"]
    gaps = f" 7월 이후 SOXX 정규장 미관측 {missing}분은 보간하지 않았다." if missing else ""
    same_minute = (f" 매수와 손절이 같은 분에 발생한 모형 거래가 {base['same_minute_round_trips']}회다."
                   if base["same_minute_round_trips"] else "")
    risk = (f" 변동성 조정 1위의 누적/절대 낙폭은 {r['vol_adjusted_best']['score']:.2f}배."
            if r["vol_adjusted_best"] else "")
    lines.extend([
        "",
        f"- {c.rule} {c.kst}{same_minute}",
        f"- 원 발표 대조 {benchmark} 일치. 이번 시험은 새 SIP 자료와 실제 단축장을 적용하고 비용 0%로 실현 손익을 잰다.{fallback}{gaps}",
        f"- 9/29까지 청산한 거래로 선정한 {f_label or '설정 없음'}의 10~12월 실현은 평균 {pct(f_avg)}, 최악 {pct(f_value)}. "
        f"원 규칙으로 10/1 현금 출발 시 {pct(r['baseline_q4_fresh_cash']['cum'])}. "
        f"직전 2개월 이동 검증의 7~12월 연결 실현은 {pct(rolls['mean_tied_paths_cum'])}.",
        f"- 왕복 기준 한 번도 안 진 설정은 {zero}.{risk} " + (ties + " " if ties else "")
        + f"원 규칙 일별 종가 평가 7~9월 {pct(base['periods']['q3']['mtm_cum'])}, 10~12월 {pct(base['periods']['q4']['mtm_cum'])}.",
        "- 달별 실현 " + " · ".join(f"{m[-2:]}월 {pct(x['cum'])}" for m, x in r["monthly"].items())
        + f". 1~6월 독립 보조 {pct(r['h1_auxiliary']['cum'])}. "
        + f"원 규칙 미청산 포함 평가 누적 {pct(base['mtm_cum'])}.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main(selected=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=[c.id for c in CANDIDATES], default=selected)
    args = parser.parse_args()
    manifest.verify(SHARED / "inputs_manifest.json")
    summaries = [run(c) for c in CANDIDATES if args.candidate is None or c.id == args.candidate]
    if args.candidate is None:
        write_json(CANDS / "p2_soxl_ema_summary.json", {
            "family": "p2_soxl_ema", "end_et": END, "basis": "원 규칙 완료 왕복, 전방 동률은 최악",
            "candidates": summaries,
        })
    for s in summaries:
        print(s["id"], s["trades"], pct(s["cum"]), pct(s["mdd"]), pct(s["q4"]), s["promising"])


if __name__ == "__main__":
    main()
