"""Replay market-turn evidence on completed bars, then score future regular sessions."""

from itertools import product
import json
from pathlib import Path
import sys

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from premarket_recovery_20261204 import backtest as base
from recovery_loss_20261204 import backtest as loss

CAL = xcals.get_calendar("XNYS")
LAST = "2026-12-03"
ALL_DAYS = [s.date().isoformat() for s in CAL.sessions_in_range("2026-06-01", "2026-12-11")]
DAYS = ALL_DAYS[1:ALL_DAYS.index(LAST) + 1]
SYMBOLS = ("QQQ", "SOXX")
STAGES = ("half", "high", "close")
RULES = [("dip", 1), *product(STAGES, (1, 2))]
PERIODS = {"design": (DAYS[0], "2026-08-31"), "forward": ("2026-09-01", LAST),
           "recent63": (DAYS[-63], LAST), "nov_decline": ("2026-11-02", "2026-11-20")}
MONTHS = {}
for month in ("09", "10", "11", "12"):
    dates = [d for d in DAYS if d[5:7] == month]
    MONTHS["2026-" + month] = (dates[0], dates[-1])
STEP = base.STEP
FINAL = HERE.parent / "recovery_lags_20261204" / "cache"


def daily_prices():
    paths = [HERE.parent / "news_recovery_20261204" / "cache", FINAL]
    data = pd.concat([pd.read_parquet(p / "sip_1Day.parquet") for p in paths])
    data = data[data.symbol.isin(SYMBOLS)].copy()
    data["date"] = data.start.dt.tz_convert(base.ET).dt.strftime("%Y-%m-%d")
    keys = ["symbol", "date"]
    assert data.groupby(keys)[["open", "close"]].nunique().le(1).all().all()
    data = data.drop_duplicates(keys).sort_values(keys)
    assert all(g.date.tolist() == [ALL_DAYS[0], *DAYS] for _, g in data.groupby("symbol"))
    return data.set_index(keys)[["open", "close"]]


def market_frames():
    feeds = {feed: base.read_feed(feed) for feed in ("boats", "sip")}
    late = pd.read_parquet(FINAL / "sip_5Min.parquet")
    frames = {}
    for symbol in SYMBOLS:
        by_day = {d: base.day_bars(feeds, symbol, base.session_windows(CAL, pd.Timestamp(d))) for d in DAYS}
        extra = late[(late.symbol == symbol) & (late.start >= base.CUTOFF)].set_index("start").sort_index()
        assert extra.index[0] == base.CUTOFF and extra.index[-1] + STEP == CAL.session_close(LAST)
        by_day[LAST] = pd.concat([by_day[LAST], extra[["open", "high", "low", "close"]].assign(phase="regular")])
        frames[symbol] = by_day
    return frames


def evidence(frames):
    events = {}
    audit = []
    for sym, by_day in frames.items():
        for d, frame in by_day.items():
            end = CAL.session_close(d)
            last_close = frame.close.get(end - STEP)
            for mode in base.MODES:
                bars = frame if mode == "full" else frame[frame.phase != "overnight"]
                required = "overnight" if mode == "full" else "pre"
                available = bars.phase.eq(required).any()
                dip = base.first_dip(bars, base.THRESHOLDS[sym]) if available else None
                rec = dict(available=bool(available), dip=None, half=None, high=None, close=None, peak=None)
                if dip:
                    at, _, peak, low = dip
                    half, _, _, high = base.recovery(bars, at, peak, low)
                    held = pd.notna(last_close) and last_close >= peak - loss.EPS
                    rec.update(dip=at, peak=peak, half=half, high=high, close=end if held else None)
                events[mode, sym, d] = rec
                audit.append(dict(mode=mode, symbol=sym, date=d, **rec))
    compared = pd.DataFrame(audit)
    old = pd.read_csv(base.HERE / "sessions.csv")
    paired = compared.merge(old.query("date < @LAST"), on=["date", "mode", "symbol"], validate="one_to_one")
    assert len(paired) == 4 * (len(DAYS) - 1)
    for a, b in (("dip", "dip_at"), ("half", "confirmed_at"), ("high", "regained_at")):
        x, y = [pd.to_datetime(paired[col], utc=True) for col in (a, b)]
        assert (x.eq(y) | (x.isna() & y.isna())).all(), (a, b)
    assert paired.close.notna().equals(paired.held_close.eq(True))
    for mode in base.MODES:
        for d in DAYS:
            q, s = [events[mode, sym, d] for sym in SYMBOLS]
            same = dict(available=q["available"] and s["available"], dip=q["dip"])
            # Common opportunity set is QQQ. A joint alert requires the same day's two actual marks.
            for key in STAGES:
                same[key] = max(q[key], s[key]) if q[key] is not None and s[key] is not None else None
            events[mode, "both", d] = same
    return events


def future_outcomes(prices):
    wide = pd.DataFrame(index=prices.loc["QQQ"].index)
    for sym in SYMBOLS:
        p = prices.loc[sym]
        entry = p.open.shift(-1)
        closes = pd.concat([p.close.shift(-j) for j in (1, 2, 3)], axis=1)
        success = closes.gt(entry, axis=0).sum(axis=1).ge(2) & (closes.iloc[:, -1] > entry)
        wide[sym + "_hit"] = success.astype("boolean").where(closes.notna().all(axis=1))
        for n in (3, 5):
            wide[sym + f"_r{n}"] = 100 * (p.close.shift(-n) / entry - 1)
    q = prices.loc["QQQ"].close
    known = q.shift(1) / q.shift(6) - 1
    wide["prior_weak"] = known.lt(0).rolling(3, min_periods=1).max().eq(1)
    wide["previous5_pct"] = 100 * known
    return wide


def observe(prices, frames, events):
    future = future_outcomes(prices)
    tape = loss.manual_tape(frames["QQQ"])
    closes = {sym: {d: bars.close for d, bars in group.items()} for sym, group in frames.items()}
    def price(sym, d, at):
        return closes[sym][d].get(at - STEP, np.nan)
    rows = []
    for mode, scope in product(base.MODES, (*SYMBOLS, "both")):
        sym = "QQQ" if scope == "both" else scope
        for stage, required in RULES:
            previous = None
            free_after = -1
            for i, d in enumerate(DAYS):
                fact = events[mode, scope, d]
                weak = bool(future.at[d, "prior_weak"])
                raw = fact[stage]
                prior = previous if previous is not None and i - previous <= 2 else None
                start_day = DAYS[prior] if required == 2 and prior is not None else d
                seen = raw is not None and (required == 1 or prior is not None)
                if raw is not None and fact["available"]:
                    previous = i
                opportunity = weak and fact["available"] and fact["dip"] is not None
                flag = opportunity and seen
                pos = ALL_DAYS.index(d)
                terminal3, terminal5 = ALL_DAYS[pos + 3], ALL_DAYS[pos + 5]
                row = dict(date=d, terminal3=terminal3, terminal5=terminal5, scope=scope, mode=mode,
                           rule=stage + str(required), available=fact["available"], prior_weak=weak,
                           dip=fact["dip"], raw=raw, opportunity=opportunity, signal=flag,
                           independent=bool(flag and i > free_after), **future.loc[d].drop("prior_weak").to_dict())
                if flag:
                    first_at = events[mode, scope, start_day]["dip"]
                    now_price = price(sym, d, raw)
                    first_price = price(sym, start_day, first_at)
                    row.update(at=raw, first_date=start_day, first_dip=first_at,
                               wait_sessions=i - DAYS.index(start_day), minutes=(raw - fact["dip"]).total_seconds() / 60,
                               spent_pct=100 * (now_price / first_price - 1), qqq_mark=price("QQQ", d, raw))
                if row["independent"]:
                    free_after = i + 3
                    exit_at = pd.Timestamp(terminal3 + " 23:55", tz=base.SEOUL).tz_convert("UTC")
                    entry_at, entry = loss.sale(tape, raw, exit_at)
                    last = tape.get(exit_at)
                    if entry is not None and pd.notna(last):
                        row.update(fill=entry_at, exit=exit_at, gross=100 * (last / entry - 1))
                rows.append(row)
    return pd.DataFrame(rows)


def statistics(ledger, first, last):
    rows = []
    for (mode, scope, rule), full in ledger.groupby(["mode", "scope", "rule"]):
        part = full[full.opportunity & full.date.between(first, last)]
        k = part[(part.terminal3 <= last) & part.QQQ_hit.notna() & part.SOXX_hit.notna()]
        marked = k[k.signal]
        independent = k[k.independent]
        fifth = independent[independent.terminal5 <= last]
        out = dict(mode=mode, scope=scope, rule=rule, opportunities=len(k), flagged=len(marked),
                   pending3=int((part.signal & (part.terminal3 > last)).sum()), independent=len(independent),
                   n5=len(fifth), wait_sessions=marked.wait_sessions.median(), minutes=marked.minutes.median(),
                   spent_pct=marked.spent_pct.median(), fills=int(independent.gross.notna().sum()),
                   trade10=independent.gross.mean() - .10, trade30=independent.gross.mean() - .30)
        for sym in SYMBOLS:
            hit = k[sym + "_hit"].eq(True)
            pos, neg = int(hit.sum()), int((~hit).sum())
            tp, tn = int((hit & k.signal).sum()), int((~hit & ~k.signal).sum())
            y = independent[sym + "_hit"]
            out.update({sym + "_hits": int(y.eq(True).sum()), sym + "_all_true": pos, sym + "_caught": tp,
                        sym + "_ba": 50 * (tp / pos + tn / neg) if pos and neg else None,
                        sym + "_rate": 100 * y.mean() if len(y) else None,
                        sym + "_r3": independent[sym + "_r3"].mean(), sym + "_r5": fifth[sym + "_r5"].mean()})
        rows.append(out)
    return pd.DataFrame(rows)


def select(metrics):
    main = metrics.query("mode == 'pre' and scope == 'QQQ'").set_index("rule")
    if "dip1" not in main.index:
        return None
    baseline = main.loc["dip1", "QQQ_rate"]
    passed = main[(main.index != "dip1") & (main.independent >= 4) & (main.QQQ_rate > baseline) &
                  (main.QQQ_ba > 50) & (main.QQQ_r3 > 0)].copy()
    if passed.empty:
        return None
    passed["priority"] = [RULES.index((rule[:-1], int(rule[-1]))) for rule in passed.index]
    return passed.sort_values(["wait_sessions", "minutes", "priority"]).index[0]


def confirm(metrics, rule, minimum):
    if not rule:
        return False
    main = metrics.query("mode == 'pre' and scope == 'QQQ'").set_index("rule")
    if rule not in main.index:
        return False
    a, b = main.loc[rule], main.loc["dip1"]
    return bool(a.independent >= minimum and a.QQQ_ba > 50 and all(
        a[sym + "_rate"] > b[sym + "_rate"] and a[sym + "_r3"] > 0 for sym in SYMBOLS))


def turns(prices, ledger):
    q = prices.loc["QQQ"].close
    candidates = []
    last = -1
    for i in range(5, len(q) - 3):
        path = q.iloc[i+1:i+4]
        if i <= last or q.iloc[i] >= q.iloc[i-5:i].min() or path.iloc[-1] <= q.iloc[i] or (path > q.iloc[i]).sum() < 2:
            continue
        candidates.append((i, q.index[i], path.index[-1]))
        last = i + 3
    rows = []
    main = ledger[ledger["mode"].eq("pre") & ledger.scope.eq("QQQ")]
    for rule, cases in main.groupby("rule"):
        for i, day, end in candidates:
            hits = cases[cases.signal & cases.date.between(day, q.index[i + 2]) & (cases["at"] >= CAL.session_close(day))]
            row = dict(rule=rule, trough=day, matured=end, low_close=q.loc[day], detected=not hits.empty)
            if not hits.empty:
                a = hits.iloc[0]
                row.update(date=a.date, at=a["at"], sessions=q.index.get_loc(a.date) - i,
                           spent_pct=100 * (a.qqq_mark / q.loc[day] - 1))
            rows.append(row)
    return pd.DataFrame(rows)


def pine_fixture(ledger):
    main = ledger[ledger.signal & ledger.scope.eq("QQQ") & ledger["mode"].eq("pre")]
    marks = {}
    for rule, bit in (("half1", 1), ("half2", 2)):
        for at in main.loc[main.rule.eq(rule), "at"]:
            opening = int((at - STEP).timestamp() * 1000)
            marks[opening] = marks.get(opening, 0) | bit
    cache = HERE / "cache"
    cache.mkdir(exist_ok=True)
    (cache / "pine_onset.json").write_text(json.dumps(marks), encoding="utf-8")


def bar_count_check(frames, events, ledger):
    two = ledger.query("mode == 'pre' and scope == 'QQQ' and rule == 'half1'")
    rows = []
    free_after = -1
    for i, day in enumerate(two.itertuples()):
        signal = None
        if day.opportunity:
            bars = frames['QQQ'][day.date].close.loc[day.dip - STEP:]
            peak = events['pre', 'QQQ', day.date]['peak']
            above = bars[bars >= (peak + bars.cummin()) / 2 - loss.EPS].loc[day.dip:]
            if not above.empty:
                signal = above.index[0] + STEP
        selected = signal is not None and i > free_after
        if selected:
            free_after = i + 3
        if day.signal:
            assert signal is not None and signal + STEP <= day.at
        rows.append(dict(date=day.date, terminal3=day.terminal3, opportunity=day.opportunity, dip=day.dip,
                         one=signal, two=day.at, one_independent=selected, two_independent=day.independent,
                         hit=day.QQQ_hit, r3=day.QQQ_r3))
    data = pd.DataFrame(rows)
    data['minutes_one'] = (data.one - data.dip).dt.total_seconds() / 60
    data['minutes_saved'] = (data.two - data.one).dt.total_seconds() / 60
    summary = {}
    for name in ('design', 'forward', 'recent63'):
        first, last = PERIODS[name]
        eligible = data[data.opportunity & (data.date >= first) & (data.terminal3 <= last)]
        triggered = eligible[eligible.one.notna()]
        extra = triggered[triggered.two.isna()]
        chosen = triggered[triggered.one_independent]
        summary[name] = dict(one_days=len(triggered), both_days=int(triggered.two.notna().sum()),
                             extra=len(extra), extra_hits=int(extra.hit.eq(True).sum()),
                             min_minutes=float(triggered.minutes_one.min()), median_minutes=float(triggered.minutes_one.median()),
                             paired_minutes_saved=float(triggered.minutes_saved.median()), independent=len(chosen),
                             hits=int(chosen.hit.eq(True).sum()), mean_r3=float(chosen.r3.mean()))
    data.to_csv(HERE / 'bar_count.csv', index=False, float_format='%.8f')
    return summary


def main():
    prices = daily_prices()
    frames = market_frames()
    events = evidence(frames)
    ledger = observe(prices, frames, events)
    pine_fixture(ledger)
    stats = {p: statistics(ledger, *bounds) for p, bounds in {**PERIODS, **MONTHS}.items()}
    chosen = select(stats["design"])
    rolling = []
    for month, (first, last) in MONTHS.items():
        prior = [d for d in DAYS if d < first][-63:]
        winner = select(statistics(ledger, prior[0], prior[-1]))
        m = stats[month]
        record = dict(month=month, train_first=prior[0], train_last=prior[-1], first=first, last=last, rule=winner)
        if winner and len(m):
            record.update(m.query("scope == 'QQQ' and mode == 'pre' and rule == @winner").iloc[0].to_dict())
        rolling.append(record)
    summary = dict(periods=PERIODS, selected=chosen, forward_pass=confirm(stats["forward"], chosen, 8),
                   recent_pass=confirm(stats["recent63"], chosen, 1))
    summary["passed"] = summary["forward_pass"] and summary["recent_pass"]
    summary["one_bar_check"] = bar_count_check(frames, events, ledger)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, data in (("prices", prices.reset_index()), ("signals", ledger),
                       ("scores", pd.concat([v.assign(period=k) for k, v in stats.items()])),
                       ("turns", turns(prices, ledger)), ("walk_forward", pd.DataFrame(rolling))):
        data.to_csv(HERE / (name + ".csv"), index=False, float_format="%.8f")
    print(summary)


if __name__ == "__main__":
    main()
