
"""Retest the two opening-shock candidates on their original broad universe."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from account import NS_MIN, Order, stamp, eval_window, is_awake, summarize
from download import ANALYSIS, CAL, SHOCK, SIP, UNIVERSE, COLS

ORIGINAL = ANALYSIS / "premarket_shock"
sys.path.insert(0, str(ORIGINAL / "code"))
import lowfind
import supports

FIXED_ID = "opening-shock-0940-tp2"
SUPPORT_ID = "opening-shock-six-supports"
FIXED = (580, -.07, .02)
SUPPORT = (6, 660, .03)
FIXED_KEYS = list(product((575, 580, 585), (-.06, -.07, -.08), (.015, .02, .025)))
SUPPORT_KEYS = list(product((5, 6, 7), (630, 660), (.02, .03, .04)))
RTH_CLOCK = CAL.schedule["close"].dt.as_unit("ns").astype("int64")
RTH_CLOSE = dict(zip(RTH_CLOCK.index.date, RTH_CLOCK))
LONG_RULE = "09:40 ET에 끝나는 5분봉 종가가 전일 정규장 종가 대비 −7% 이하이면 그 종가에 매수한다. 당일 +2% 지정가에 닿으면 청산하고 미체결이면 다음 정규장 시가에 청산한다."
SUPPORT_RULE = "전날 및 당일 확인된 좌우 15분 피벗을 0.5% 폭으로 묶는다. 선이 당일 누적 고가 이하이고 종가가 그 선보다 0.2% 넘게 낮으면 붕괴로 센다. 09:45 이상 11:00 ET 미만의 첫 −7% 이하·6개 이상 붕괴 봉에 매수한다. +3% 지정가와 진입까지의 저가 −1% 손절, 미체결 시 다음 정규장 시가 청산이다."


def config(key, pivot):
    a, b, c = key
    if pivot:
        return dict(lines=a, entry_end_et_exclusive=f"{b//60:02d}:{b%60:02d}", tp=c, stop_below_low=.01)
    return dict(entry_time_et=f"{a//60:02d}:{a%60:02d}", crash_threshold=b, tp=c)


class Bars:
    def __init__(self, frame, mins):
        self.frame = frame
        self.open, self.high, self.low, self.close = frame[COLS[:4]].to_numpy().T
        self.tk = frame.index.as_unit("ns").asi8
        self.step = mins * NS_MIN
        self.end = self.tk + self.step
        self.clock = (frame.index.hour * 60 + frame.index.minute).to_numpy() + mins
        self.running_low = np.minimum.accumulate(self.low)
        self.day = frame.index[0].date()
        self.day_close = RTH_CLOSE[self.day]


def day_bars(path, needed):
    raw = pd.read_parquet(path)
    raw = raw[raw.symbol.isin(needed)].sort_values("stamp")
    raw = raw[raw.stamp.dt.as_unit("ns").astype("int64") < RTH_CLOSE[path_day(path)]]
    by_sym = {s: d.set_index("stamp")[COLS] for s, d in raw.groupby("symbol", sort=False)}
    result = {1: by_sym}
    for mins in (3, 5):
        d = raw.assign(stamp=raw.stamp.dt.floor(f"{mins}min"))
        merged = d.groupby(["symbol", "stamp"], sort=False).agg(
            dict(Open="first", High="max", Low="min", Close="last", Volume="sum"))
        result[mins] = {s: g.droplevel("symbol") for s, g in merged.groupby(level="symbol", sort=False)}
    return result


def path_day(path):
    return pd.Timestamp(path.stem).date()


def first(mask):
    found = np.flatnonzero(mask)
    return int(found[0]) if len(found) else None


def shock_trade(sym, b, i, tp, next_day, next_open, stop, delay=False):
    signal = min(b.end[i], b.day_close)
    j0 = i+1
    if delay:
        if j0 >= len(b.open):
            return None
        buy, entry = b.open[j0], b.tk[j0]
        if entry - signal >= b.step or entry >= b.day_close:
            return None
    else:
        buy, entry = b.close[i], signal
    target = buy * (1+tp)
    barrier = b.running_low[i] * .99
    tp_j = first(b.high[j0:] >= target)
    sl_j = first(b.low[j0:] <= barrier) if stop else None
    if sl_j is not None and (tp_j is None or sl_j <= tp_j):
        j = j0 + sl_j
        return Order(sym, signal, entry, min(b.end[j], b.day_close), buy, min(b.open[j], barrier), "손절")
    if tp_j is not None:
        return Order(sym, signal, entry, min(b.end[j0+tp_j], b.day_close), buy, target, "익절")
    if pd.isna(next_day) or pd.isna(next_open):
        return Order(sym, signal, entry, np.iinfo(np.int64).max, buy, 0, "미청산")
    return Order(sym, signal, entry, stamp(str(next_day)) + 570 * NS_MIN, buy, float(next_open), "다음 시가")


def fixed_index(b, t, depth):
    i = int(np.searchsorted(b.clock, t, side="right")) - 1
    if i < 0 or b.clock[i] <= t - 5 or b.dd[i] > depth:
        return None
    return i


def opening_reference():
    src = ORIGINAL / "results"
    times, sup = src / "timeslot.csv", src / "supports_trades.csv"
    orig = pd.read_csv(times).query("t == 580")
    old = pd.read_csv(sup)
    old = old[(old.w == 15) & (old.n == 6) & (old.tp == .03) & (old.stop == "all") & old.awake]
    paths = {FIXED_ID: {times}, SUPPORT_ID: {sup}}
    out = {}
    for id_, data, ret, is_pivot, cells in (
        (FIXED_ID, orig, "+2%", False, (("앞", 5), ("뒤", 5), ("뒤", 1))),
        (SUPPORT_ID, old, "ret", True, (("앞", 5), ("뒤", 5), ("뒤", 3))),
    ):
        checks = {}
        for w, mins in cells:
            d = data[(data.win == w) & (data.bar == mins)].sort_values(["day", "ticker"])
            result = {"original_rows": len(d), "original_mean": float(d[ret].mean()),
                      "original_strict_before_1100_rows": None}
            if is_pivot:
                strict = d[d["at"] < "11:00"]
                result["original_strict_before_1100_rows"] = len(strict)
                result["original_strict_before_1100_mean"] = float(strict[ret].mean())
            errors = []
            for rec in d.iloc[np.unique(np.linspace(0, len(d)-1, num=32, dtype=int))].to_dict("records"):
                sym, day = rec["ticker"], rec["day"]
                got = lowfind.regular_bars(sym, day, mins, with_prev=True, with_next=True)
                if got is None:
                    continue
                p = Path(lowfind.CACHE5 if mins == 5 else lowfind.CACHE1) / f"{5 if mins == 5 else 1}m_{sym}_{day}.parquet"
                paths[id_].add(p)
                frame, c0, nxt_open, prev, nxt = got
                b = Bars(frame, mins)
                b.dd = b.close / c0 - 1
                if is_pivot:
                    cnt, _ = supports.broken_counts(frame, prev, mins, 15)
                    i = first((b.clock >= 585) & (b.clock <= 660) & (b.dd <= -.07) & (cnt >= 6))
                    target = .03
                else:
                    i, target = fixed_index(b, 580, -.07), .02
                if i is None:
                    raise AssertionError((id_, sym, day))
                r, _ = lowfind.outcome(frame, mins, i, b.close[i], b.running_low[i], nxt_open, target,
                                       "all" if is_pivot else "none")
                if not pd.isna(nxt_open):
                    test = shock_trade(sym, b, i, target, nxt.index[0].date(), nxt_open, is_pivot)
                    assert abs(test.ret - r) < 1e-10
                errors.append(abs(float(rec[ret])-r))
            if errors:
                assert max(errors) < 1e-10, (id_, w, mins, max(errors))
            result.update(replayed=len(errors), max_abs_ret_error=max(errors, default=None))
            checks[f"{w}{mins}"] = result
        out[id_] = checks
    return out, paths


def collect():
    epath = SHOCK / "events.parquet"
    e = pd.read_parquet(epath)
    universe_paths = {UNIVERSE, epath, *sorted((SHOCK / "daily").glob("*.parquet"))}
    minutes = SHOCK / "m1"
    fixed = {k: [] for k in FIXED_KEYS}
    support = {k: [] for k in SUPPORT_KEYS}
    extras = defaultdict(list)
    tracks = defaultdict(list)
    missing, c0diff = 0, 0
    events = {dt: frame for dt, frame in e.groupby("day")}
    needed = defaultdict(set)
    for day, day_events in events.items():
        needed[day].update(day_events.symbol)
        for row in day_events.itertuples(index=False):
            needed[row.prev].add(row.symbol)
    previous_d, previous_b = None, None
    for day, group in sorted(needed.items()):
        p = minutes / f"{day}.parquet"
        universe_paths.add(p)
        bb = day_bars(p, group)
        if day not in events:
            previous_d, previous_b = day, bb
            continue
        for row in events[day].itertuples(index=False):
            s, nxt, op = row.symbol, row.next, row.next_open
            prev = previous_b[5].get(s) if previous_b is not None and previous_d == row.prev else None
            if s not in bb[5] or prev is None:
                missing += 1
                continue
            c0 = prev.Close.iloc[-1]
            if abs(c0 / row.c0 - 1) > .01:
                c0diff += 1
            b5 = Bars(bb[5][s], 5)
            b5.dd = b5.close / c0 - 1
            tracks[s].append((b5.day_close, b5.close[-1]))
            # Next-session marks use the actual trading calendar, including early closes.
            for key in FIXED_KEYS:
                t, depth, tp = key
                i = fixed_index(b5, t, depth)
                if i is not None:
                    fixed[key].append(shock_trade(s, b5, i, tp, nxt, op, False))
                    if key == FIXED:
                        delayed = shock_trade(s, b5, i, tp, nxt, op, False, delay=True)
                        if delayed:
                            extras["fixed_delayed"].append(delayed)

            ok5 = (b5.clock >= 585) & (b5.clock < 660) & (b5.dd <= -.07)
            if ok5.any():
                cnt, _ = supports.broken_counts(b5.frame, prev, 5, 15)
                awake = is_awake(b5.end)
                for key in SUPPORT_KEYS:
                    n, end, tp = key
                    cond = ok5 & (b5.clock < end) & (cnt >= n)
                    i = first(cond)
                    if i is not None:
                        t = shock_trade(s, b5, i, tp, nxt, op, True)
                        support[key].append(t)
                    if key == SUPPORT:
                        if i is not None:
                            delayed = shock_trade(s, b5, i, tp, nxt, op, True, delay=True)
                            if delayed:
                                extras["support_delayed"].append(delayed)
                        j = first(cond & awake)
                        if j is not None:
                            extras["support_kst"].append(shock_trade(s, b5, j, tp, nxt, op, True))
                            delayed = shock_trade(s, b5, j, tp, nxt, op, True, delay=True)
                            if delayed is not None and is_awake([delayed.entry])[0]:
                                extras["support_kst_delayed"].append(delayed)

            fr1 = bb[1][s]
            around_open = fr1[(fr1.index.hour == 9) & ((fr1.index.minute >= 35) & (fr1.index.minute <= 39))]
            if len(around_open) and around_open.Close.iloc[-1] / c0 - 1 <= -.07:
                b1 = Bars(fr1, 1)
                b1.dd = b1.close / c0 - 1
                j = fixed_index(b1, 580, -.07)
                if j is not None:
                    extras["fixed_1m"].append(shock_trade(s, b1, j, .02, nxt, op, False))
            b3 = Bars(bb[3][s], 3)
            cond = (b3.clock >= 585) & (b3.clock < 660) & (b3.close / c0 - 1 <= -.07)
            if cond.any():
                cnt, _ = supports.broken_counts(b3.frame, previous_b[3].get(s), 3, 15)
                j = first(cond & (cnt >= 6))
                if j is not None:
                    extras["support_3m"].append(shock_trade(s, b3, j, .03, nxt, op, True))
        previous_d, previous_b = day, bb
    for row in (*fixed.values(), *support.values(), *extras.values()):
        row.sort(key=lambda x: (x.signal, x.symbol))
    marks = {s: (np.asarray(t, dtype=np.int64), np.asarray(p)) for s, rows in tracks.items() for t, p in [zip(*rows)]}
    return fixed, support, extras, marks, universe_paths, dict(screened_events=len(e), missing_minute_pair=missing,
                                                              official_vs_minute_prevclose_above_1pct=c0diff)


def first_half():
    """Run the baselines on the available SIP overlap with the shock universe."""
    universe = json.loads(UNIVERSE.read_text(encoding="utf-8"))
    base = SIP / "alp1m_2026h1"
    outputs = {FIXED_ID: [], SUPPORT_ID: []}
    paths, count = set(), 0
    for p in sorted(base.glob("*.parquet")):
        s = p.stem
        tail = SIP / "alp1m" / p.name
        if s in ("SPY", "QQQ") or s not in universe or not tail.exists():
            continue
        u = universe[s]
        shares = u["cap"] / u["price"]
        raw = pd.concat([pd.read_parquet(v, columns=COLS).loc[a:b] for v, a, b in (
            (p, "2025-12-29", "2026-06-23"), (tail, "2026-06-24", "2026-07-01"))])
        minute = raw.index.hour * 60 + raw.index.minute
        raw = raw[(minute >= 570) & (minute < 960)]
        if raw.empty:
            continue
        count += 1
        paths.update((p, tail))
        five = lowfind._resample(raw, 5)
        five = five[five.index.as_unit("ns").asi8 < np.asarray([RTH_CLOSE[d] for d in five.index.date])]
        daily = five.groupby(five.index.date).agg(open=("Open", "first"), close=("Close", "last"),
                                                  low=("Low", "min"))
        daily["prev"] = daily.close.shift()
        daily["next_open"] = daily.open.shift(-1)
        daily["next_day"] = pd.Series(daily.index, index=daily.index).shift(-1)
        days = (daily["prev"] * shares >= 1e9) & (daily.open / daily["prev"] - 1 > -.60)
        days &= daily.low / daily["prev"] - 1 <= -.07
        dates = daily.index
        for idx in np.flatnonzero(days.to_numpy()):
            day = dates[idx]
            if not "2026-01-01" <= str(day) < "2026-07-01":
                continue
            row = daily.iloc[idx]
            b = Bars(five.loc[str(day)], 5)
            b.dd = b.close / row["prev"] - 1
            i = fixed_index(b, 580, -.07)
            if i is not None:
                outputs[FIXED_ID].append(shock_trade(s, b, i, .02, row.next_day, row.next_open, False))
            ok = (b.clock >= 585) & (b.clock < 660) & (b.dd <= -.07)
            if ok.any():
                cnt, _ = supports.broken_counts(b.frame, five.loc[str(dates[idx-1])], 5, 15)
                i = first(ok & (cnt >= 6))
                if i is not None:
                    outputs[SUPPORT_ID].append(shock_trade(s, b, i, .03, row.next_day, row.next_open, True))
    summary = {}
    for id_, orders in outputs.items():
        orders.sort(key=lambda x: (x.signal, x.symbol))
        summary[id_] = dict(symbols=count, metrics=eval_window(orders, "2026-01-01", "2026-07-01"),
                            scope="원 연구 우주와 기존 Alpaca SIP 패널이 겹치는 종목")
    return summary, paths


def run():
    source_results, source_paths = opening_reference()
    fixed, support, extra, marks, used, coverage = collect()
    h1, h1_paths = first_half()
    result = []
    for id_, base, rows, is_pivot, rule, checks in [
        (FIXED_ID, FIXED, fixed, False, LONG_RULE, ("fixed_1m", "fixed_delayed")),
        (SUPPORT_ID, SUPPORT, support, True, SUPPORT_RULE,
         ("support_3m", "support_delayed", "support_kst", "support_kst_delayed")),
    ]:
        notes = [
            "원래 표는 시점별 동일 금액 종목 행의 평균이다. 원 Yahoo 표를 표본 행으로 재생하고 SIP로 기간을 늘려 한 자리 복리로 계산했다.",
            "일봉 저가 −5.5%로 분봉을 수집하고, 당시 연구 종목표와 시총 추정 10억 달러·시가 갭 −60% 초과 조건을 적용했다. 주식 수는 원 연구 스냅샷이다.",
            "동시 신호는 티커 순, 익절·손절 같은 봉은 손절 우선, 장중 해제는 봉 마감 시점으로 보수적으로 기록했다. 정규장 시가는 SIP 일봉 시가다.",
            "다음 정규장 자료가 없는 보유분은 미청산 건으로 기록했다. 월·분기는 청산 ET, 앞→뒤 선택은 9/30 00:00 ET 전 청산만 썼다.",
            "신호봉 종가 가정과 다음 봉 시가 진입을 둘 다 계산했다. 지정가에 가격이 닿더라도 매매 체결은 호가와 수량에 좌우된다.",
        ]
        if is_pivot:
            notes.append("원 보고서는 11:00 마감도 포함한다. 후보의 요청에 따라 11:00 마감은 제외했고 원 Yahoo 표도 두 경계를 별도로 대조했다.")
        periods = {"앞5": ("2026-08-10", "2026-09-06"), "뒤5": ("2026-09-08", "2026-10-07")}
        confirmation_rows = {k: eval_window(extra[k], marks=marks) for k in checks}
        sip_windows = {k: eval_window(rows[base], first, end) for k, (first, end) in periods.items()}
        confirmed = dict(original_yahoo=source_results[id_], matching_sip_windows=sip_windows, **confirmation_rows)
        implement = dict(
            full_rule=False,
            detail=("신호 KST 22:40/23:40. 신호 확인 후 주문은 다음 봉 시가로 점검했다. 익절 지정가를 유지하고 다음 정규장 시가에 대응."
                    if not is_pivot else
                    "표준시 KST 자정 이후 정규장 신규 주문 제외. 신호 확인 후 다음 봉 시가를 점검했고 수면 중 지정가·손절을 유지한다."),
            restricted_metrics=confirmed.get("support_kst_delayed", confirmed.get("fixed_delayed")),
        )
        r, trades = summarize(id_, "data/derived/analysis/premarket_shock", rule, base,
                             {k: config(k, is_pivot) for k in rows}, rows, marks,
                             used | source_paths[id_] | h1_paths, notes, implement, confirmed,
                             "Alpaca SIP 1분봉 및 일봉, 원 Yahoo Finance 대조", auxiliary=coverage,
                             half_year=h1[id_])
        print(id_, len(trades), r["baseline_rule_metrics"]["cum"], flush=True)
        result.append(r)
    return result
