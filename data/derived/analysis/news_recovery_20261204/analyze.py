"""Replay a fixed semiconductor news ledger against US session prices and recovery alerts."""

import json

import exchange_calendars as xcals
import pandas as pd

from fetch import CACHE, HERE, base

CAL = xcals.get_calendar("XNYS")
CASES = ("wire-129517499", "wire-135724349")


def news_at(events, when):
    past = events[(events.available_at > when - pd.Timedelta(hours=48)) & (events.available_at <= when)]
    pos = sorted(set(past.loc[past.direction == 1, "origin"]))
    neg = sorted(set(past.loc[past.direction == -1, "origin"]))
    if max(len(pos), len(neg)) >= 2 and len(pos) != len(neg):
        state = "positive" if len(pos) > len(neg) else "negative"
    elif pos and neg:
        state = "mixed"
    else:
        state = "single" if pos or neg else "quiet"
    return dict(state=state, positive=len(pos), negative=len(neg), positive_origins="|".join(pos),
                negative_origins="|".join(neg), event_ids="|".join(past.id))


def daily_frame(events, bars, closes):
    rows = []
    for day in CAL.sessions_in_range("2026-06-01", base.CUTOFF.tz_convert(base.ET).date()):
        op, cl = CAL.session_open(day), CAL.session_close(day)
        row = dict(date=day.date().isoformat(), asof=op - base.STEP,
                   **news_at(events, op - base.STEP))
        for sym in ("SOXX", "QQQ"):
            if cl <= base.CUTOFF:
                quote = closes.loc[(sym, row["date"])]
                row[sym + "_open"], row[sym + "_close"] = quote.open, quote.close
            else:
                row[sym + "_open"] = bars[sym].at[op, "open"]
                row[sym + "_close"] = None
        rows.append(row)
    data = pd.DataFrame(rows)
    data["prior_5d_pct"] = 100 * (data.SOXX_close.shift(1) / data.SOXX_close.shift(6) - 1)
    data["next_date"] = data.date.shift(-1)
    for sym in ("SOXX", "QQQ"):
        data[sym + "_pct"] = 100 * (data[sym + "_close"].shift(-1) / data[sym + "_open"] - 1)
    data["relative_pp"] = data.SOXX_pct - data.QQQ_pct
    start = data.state.ne(data.state.shift())
    eligible = data.prior_5d_pct.notna() & data["asof"].ge(base.FIRST + pd.Timedelta(hours=48))
    positive = (data.state == "positive") & (data.prior_5d_pct > 0)
    negative = (data.state == "negative") & (data.prior_5d_pct < 0)
    occupied = set()
    groups = {}
    for i in data.index[eligible & start & (positive | negative)]:
        if i not in occupied:
            groups[i] = "up_cluster" if positive[i] else "down_cluster"
            occupied.update((i, i + 1))
    # Same-trend controls. Reserve both sessions of the treatments, then take
    # the first nonoverlapping pair in chronological order, without using returns.
    for i in data.index[eligible & ~data.state.isin(["positive", "negative"]) & data.prior_5d_pct.ne(0)]:
        if i not in occupied and i + 1 not in occupied:
            groups[i] = "up_control" if data.at[i, "prior_5d_pct"] > 0 else "down_control"
            occupied.update((i, i + 1))
    data["group"] = data.index.map(groups)
    chosen = data.index[data.group.notna()].to_list()
    assert all(b - a > 1 for a, b in zip(chosen, chosen[1:]))
    return data


def signal_frame(events):
    parent = HERE.parent
    old = pd.read_csv(parent / "premarket_recovery_20261204" / "sessions.csv")
    loss = pd.read_csv(parent / "recovery_loss_20261204" / "sessions.csv")
    rows = []
    for kind, frame, col, outcome in (("half", old, "confirmed_at", "held_close"),
                                     ("weak", loss, "warn_at", "day2_failed")):
        sample = frame[(frame.symbol == "SOXX") & frame[col].notna()]
        for r in sample.to_dict("records"):
            at = pd.Timestamp(r[col]).tz_convert("UTC")
            # A full 48-hour history must be available even for a June 2 alert.
            if at < base.FIRST + pd.Timedelta(hours=48):
                continue
            rows.append(dict(date=r["date"], end_date=r["date"] if kind == "half" else r["next_date"],
                             mode=r["mode"], signal=kind, at=at, **news_at(events, at),
                             outcome=r[outcome], day1_failed=r.get("day1_failed"),
                             recovery_peak=r.get("peak"), warning_line=r.get("line")))
    data = pd.DataFrame(rows).sort_values(["at", "mode", "signal"])
    assert not data.duplicated(["date", "mode", "signal"]).any()
    return data


def return_summary(data, direction):
    if data.empty:
        return {"n": 0}
    return dict(n=len(data), aligned=int((direction * data.SOXX_pct > 0).sum()),
                mean=round(float(data.SOXX_pct.mean()), 3), median=round(float(data.SOXX_pct.median()), 3),
                qqq_mean=round(float(data.QQQ_pct.mean()), 3),
                relative=round(float(data.relative_pp.mean()), 3))


def continuation_checks(groups):
    checks = {}
    for side, sign in (("up", 1), ("down", -1)):
        treatment, control = groups[side + "_cluster"], groups[side + "_control"]
        checks[side] = {"at_least_ten": treatment["n"] >= 10,
                        "beats_control_in_direction": sign * (treatment["mean"] - control["mean"]) > 0
                        if min(treatment["n"], control["n"]) else None}
    return checks


def rating_reactions(events, daily, closes):
    keys = []
    for item in events[events.kind == "rating"].itertuples():
        day = daily["asof"].searchsorted(item.available_at)
        if day < len(daily):
            keys.append(dict(i=day, symbol=item.symbol, direction=item.direction, event=item.id))
    rows = []
    for (index, symbol), notes in pd.DataFrame(keys).groupby(["i", "symbol"]):
        date = daily.at[index, "date"]
        end = daily.at[index, "next_date"]
        if pd.isna(end) or end > base.LAST_COMPLETE or notes.direction.nunique() > 1:
            continue
        stock_return = 100 * (closes.at[(symbol, end), "close"] / closes.at[(symbol, date), "open"] - 1)
        rows.append(dict(i=index, date=date, end_date=end, symbol=symbol, direction=notes.direction.iloc[0],
                         events="|".join(notes.event), stock_pct=stock_return, sector_pct=daily.at[index, "SOXX_pct"]))
    frame = pd.DataFrame(rows)
    frame["selected"] = False
    for _, group in frame.groupby("direction"):
        last_end = -1
        for i, same_day in group.groupby("i", sort=True):
            if i > last_end:
                frame.loc[same_day.index, "selected"] = True
                last_end = i + 1
    return frame.drop(columns="i")


def summarize(daily, signals):
    completed = daily[daily.date.between("2026-06-02", base.LAST_COMPLETE)]
    periods = {"all": (completed.date.iloc[0], base.LAST_COMPLETE), "design": ("2026-06-02", "2026-08-31"),
               "forward": ("2026-09-01", base.LAST_COMPLETE),
               "recent63": (completed.date.iloc[-63], base.LAST_COMPLETE)}
    for month, block in completed.groupby(completed.date.str[:7]):
        periods[month] = (block.date.min(), block.date.max())
    results = {}
    for name, (start, end) in periods.items():
        d = daily[daily.date.between(start, end) & daily.next_date.le(end) & daily.SOXX_pct.notna()]
        groups = {f"{side}_{kind}": return_summary(d[d.group == f"{side}_{kind}"], sign)
                  for side, sign in (("up", 1), ("down", -1)) for kind in ("cluster", "control")}
        s = signals[signals.date.between(start, end) & signals.end_date.le(end) & signals.outcome.notna()]
        by_signal = []
        for (mode, signal, state), g in s.groupby(["mode", "signal", "state"]):
            by_signal.append(dict(mode=mode, signal=signal, state=state, n=len(g),
                                  outcome=int(g.outcome.eq(True).sum()),
                                  day1_failed=int(g.day1_failed.eq(True).sum()) if signal == "weak" else None))
        known = daily[daily.date.between(start, end) & daily.prior_5d_pct.notna()]
        news_by_trend = {trend: sample.state.value_counts().to_dict()
                         for trend, sample in (("up", known[known.prior_5d_pct > 0]),
                                               ("down", known[known.prior_5d_pct < 0]))}
        results[name] = dict(start=start, end=end, groups=groups, signals=by_signal, news_by_trend=news_by_trend)
    checks = continuation_checks(results["forward"]["groups"])
    rolling = []
    for month in [name for name in periods if name.startswith("2026-") and name >= "2026-09"]:
        first = results[month]["start"]
        recent = completed[completed.date < first].tail(63)
        prior = daily[daily.date.ge(recent.date.min()) & daily.next_date.lt(first) & daily.SOXX_pct.notna()]
        prior_groups = {f"{side}_{kind}": return_summary(prior[prior.group == f"{side}_{kind}"], sign)
                        for side, sign in (("up", 1), ("down", -1)) for kind in ("cluster", "control")}
        allowed = all(all(v.values()) for v in continuation_checks(prior_groups).values())
        rolling.append(dict(apply_month=month, history_start=recent.date.min(), history_end=recent.date.max(),
                            up=prior_groups["up_cluster"]["n"], down=prior_groups["down_cluster"]["n"],
                            allowed=allowed))
    return dict(cutoff=base.CUTOFF.isoformat(), periods=results, checks=checks, rolling=rolling,
                passed=all(all(values.values()) for values in checks.values()))


def case_frame(events, bars, closes):
    rows = []
    for ident in CASES:
        item = events[events.id == ident].iloc[0]
        at = item.available_at
        day = pd.Timestamp(at.tz_convert(base.ET).date())
        op, cl = CAL.session_open(day), CAL.session_close(day)
        last = CAL.session_close(CAL.previous_session(day))
        nxt = CAL.session_close(CAL.next_session(day))
        marks = [("prior_close", last), ("before", at), ("after_60m", at + pd.Timedelta(hours=1)),
                 ("regular_open", op), ("day_close", cl), ("next_close", nxt)]
        if cl > base.CUTOFF:
            marks.append(("snapshot", base.CUTOFF))
        for ticker in ("MU", "SOXX", "QQQ"):
            tape = bars[ticker]
            for label, reference in marks:
                if reference > base.CUTOFF:
                    continue
                key = (ticker, reference.tz_convert(base.ET).date().isoformat())
                if label in ("prior_close", "day_close", "next_close"):
                    bar_at, price = reference, closes.at[key, "close"]
                elif label == "regular_open" and key in closes.index:
                    bar_at, price = reference, closes.at[key, "open"]
                elif label == "regular_open":
                    bar_at, price = reference, tape.at[reference, "open"]
                else:
                    pos = tape.index.searchsorted(reference - base.STEP, side="right") - 1
                    bar_at = tape.index[pos] + base.STEP
                    assert pos >= 0 and bar_at <= reference and reference - bar_at < base.STEP
                    price = tape.close.iloc[pos]
                rows.append(dict(id=ident, origin=item.origin, news_at=at, symbol=ticker, label=label,
                                 price_at=bar_at, price=price))
    result = pd.DataFrame(rows)
    for label in ("before", "prior_close"):
        refs = result[result.label == label].set_index(["id", "symbol"]).price
        prices = result.set_index(["id", "symbol"]).index.map(refs)
        result["pct_from_" + label] = (result.price / prices - 1) * 100
    return result


def main():
    events = pd.read_csv(HERE / "events.csv", parse_dates=["available_at"])
    bars = base.read_feed("sip")
    bars["MU"] = pd.read_parquet(CACHE / "sip_5Min.parquet").set_index("start").sort_index()
    settled = pd.read_parquet(CACHE / "sip_1Day.parquet")
    settled["date"] = settled.start.dt.tz_convert(base.ET).dt.strftime("%Y-%m-%d")
    closes = settled[settled.date <= base.LAST_COMPLETE].set_index(["symbol", "date"])
    assert closes.index.is_unique
    daily = daily_frame(events, bars, closes)
    signals = signal_frame(events)
    cases = case_frame(events, bars, closes)
    ratings = rating_reactions(events, daily, closes)
    for name, data in (("daily", daily), ("signals", signals), ("cases", cases), ("rating_reactions", ratings)):
        data.to_csv(HERE / (name + ".csv"), index=False, float_format="%.6f", lineterminator="\n")
    result = summarize(daily, signals)
    for period in result["periods"].values():
        r = ratings[ratings.selected & ratings.date.ge(period["start"]) & ratings.end_date.le(period["end"])]
        per_date = r.groupby(["date", "direction"])[["stock_pct", "sector_pct"]].mean().reset_index()
        period["ratings"] = {str(sign): dict(n=len(g), aligned=int((g.stock_pct * sign > 0).sum()),
                                             mean=round(float(g.stock_pct.mean()), 3),
                                             relative_soxx=round(float((g.stock_pct - g.sector_pct).mean()), 3))
                             for sign, g in per_date.groupby("direction")}
    (HERE / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    for period in ("design", "forward", "recent63"):
        print(period, result["periods"][period]["groups"])
    print(result["checks"])


if __name__ == "__main__":
    main()
