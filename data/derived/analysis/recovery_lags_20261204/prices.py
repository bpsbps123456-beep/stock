"""Replay four fixed price checkpoints against the original signal at the same time."""

from itertools import product
import json

import pandas as pd

from market import CAL, EPS, HERE, PERIODS, SETTLED, STEP, base, closing_case, load_signals, loss, plot_news_days, recent_recoveries

CANDIDATES = tuple(product((60, 120), (50, 75)))


def checkpoint(frame, dip_at, peak, dip_close, minutes):
    at = dip_at + pd.Timedelta(minutes=minutes)
    trailing = frame.close.loc[dip_at:at - STEP]
    expected = [at - 2 * STEP, at - STEP]
    if len(trailing) < 2 or list(trailing.tail(2).index) != expected:
        return at, None, None, None
    low = trailing.cummin().clip(upper=dip_close)
    return at, trailing.tail(2), low.tail(2), (peak + low.iloc[-1]) / 2


def replay():
    feeds = {f: base.read_feed(f) for f in ("boats", "sip")}
    daily = load_signals()
    rows = []
    for symbol, part in daily.groupby("symbol"):
        frames = {d: base.day_bars(feeds, symbol, base.session_windows(CAL, pd.Timestamp(d)))
                  for d in sorted(set(part.date))}
        tape = loss.manual_tape(frames)
        for d in part[part.available & part.dip_at.notna()].itertuples():
            bars = frames[d.date]
            exit_at = pd.Timestamp(d.date + " 23:55", tz=base.SEOUL).tz_convert("UTC")
            terminal = pd.Timestamp(d.terminal_date + " 23:55", tz=base.SEOUL).tz_convert("UTC")
            for minutes in (60, 120):
                at, closes, lows, mid = checkpoint(bars, d.dip_at, d.peak, d.dip_close, minutes)
                valid = mid is not None
                past_half = pd.notna(d.confirmed_at) and d.confirmed_at <= at
                past_weak = pd.notna(d.warn_at) and d.warn_at <= at
                fill_status, _, gross = base.simulate_fill(bars, at, exit_at)
                action = {}
                if valid and d.eligible:
                    fail0 = bool(d.regular_close < mid - EPS) if pd.notna(d.regular_close) else None
                    fail1 = bool(d.close1 < mid - EPS) if pd.notna(d.close1) else None
                    fail_both = False if fail0 is False else (fail1 if fail0 else None)
                    action = dict(warn_at=at, warning_close=closes.iloc[-1], day1_failed=fail0, day2_failed=fail_both)
                    loss.score_actions(action, tape, CAL.session_close(d.date), CAL.session_close(d.next_date), terminal)
                for portion in (50, 75):
                    above = closes >= lows + (d.peak - lows) * portion / 100 - EPS if valid else None
                    strong = valid and bool(above.all())
                    weak = valid and d.eligible and bool((~above).all())
                    rows.append(dict(date=d.date, next_date=d.next_date, terminal_date=d.terminal_date,
                        symbol=symbol, mode=d.mode, minutes=minutes, portion=portion, eligible=d.eligible,
                        checkpoint=at, valid=valid, mid=mid, strong=strong, weak=weak, base_strong=past_half,
                        base_weak=past_weak, held=d.held_close, broken=d.break_when != "none" if pd.notna(d.break_when) else None,
                        fill_status=fill_status, fill_pct=gross,
                        **{k: v for k, v in action.items() if k.endswith(("_edge", "_sell"))}))
    all_rows = pd.DataFrame(rows).sort_values(["symbol", "mode", "minutes", "portion", "date"])
    assert not all_rows.duplicated(["date", "symbol", "mode", "minutes", "portion"]).any()
    return all_rows


def classify(frame, label, flag):
    y, p = frame[label].eq(True), frame[flag].eq(True)
    tp, tn = int((y & p).sum()), int((~y & ~p).sum())
    pos, neg = int(y.sum()), int((~y).sum())
    return dict(n=len(frame), positive=pos, negative=neg, flags=int(p.sum()), hits=tp,
                true_negative=tn, recall=100 * tp / pos if pos else None,
                precision=100 * tp / p.sum() if p.any() else None,
                ba=50 * (tp / pos + tn / neg) if pos and neg else None)


def statistics(data, first, last):
    frames = data[data.date.between(first, last)]
    records = []
    for (sym, mode, minutes, portion), group in frames.groupby(["symbol", "mode", "minutes", "portion"]):
        for leg, label in (("strong", "held"), ("weak", "broken")):
            group_leg = group if leg == "strong" else group[group.eligible & (group.next_date <= last)]
            known = group_leg[group_leg[label].notna()]
            c, b = [classify(known, label, name) for name in (leg, "base_" + leg)]
            delta = c["ba"] - b["ba"] if c["ba"] is not None else None
            records.append(dict(symbol=sym, mode=mode, minutes=minutes, portion=portion, leg=leg,
                missing_bars=int((~known.valid).sum()), delta_ba=delta, **c, **{"base_" + k: v for k, v in b.items()}))
    return pd.DataFrame(records)


def rank(metrics):
    ranked = []
    for m, fraction in CANDIDATES:
        part = metrics.query("symbol == 'SOXX' and mode == 'pre' and minutes == @m and portion == @fraction")
        if len(part) == 2 and (part["flags"] >= 5).all() and part.delta_ba.notna().all():
            ranked.append((float(part.delta_ba.min()), (m, fraction)))
    return max(ranked, key=lambda v: v[0]) if ranked else (None, None)


def execution(data, first, last):
    results = []
    for (sym, mode, minutes, portion), group in data.groupby(["symbol", "mode", "minutes", "portion"]):
        part = group[group.date.between(first, last)]
        common = part[(part.fill_status != "missing") | ~(part.strong | part.base_strong)]
        reference = dict(symbol=sym, mode=mode, minutes=minutes, portion=portion)
        for flag in ("strong", "base_strong"):
            filled = common[flag] & (common.fill_status == "filled")
            for cost in (.10, .30):
                net = (common.fill_pct - cost).where(filled, 0.)
                results.append(dict(**reference, strategy=flag, action="entry", cost=cost, comparable=len(common),
                    missing=len(part) - len(common), triggered=int(common[flag].sum()), filled=int(filled.sum()),
                    mean=float(net.mean()) if len(net) else None, per_fill=float(net[filled].mean()) if filled.any() else None))

        # One shared opportunity calendar for candidate, old warning, and a holder. Do not
        # restart with an overlapping position at an evaluation boundary.
        free_after = ""
        picked = []
        for row in group[group.valid & group.eligible & (group.weak | group.base_weak)].itertuples():
            if row.date <= free_after:
                continue
            free_after = row.terminal_date
            if first <= row.date and row.terminal_date <= last:
                picked.append(row.Index)
        matched = group.loc[picked]
        good = matched.dropna(subset=[a + "_edge" for a in loss.ACTIONS])
        for flag in ("weak", "base_weak"):
            for action in loss.ACTIONS:
                made = good[flag] & good[action + "_sell"].eq(True)
                for cost in (.10, .30):
                    net = good[action + "_edge"].where(good[flag], 0.) - cost * made
                    results.append(dict(**reference, strategy=flag, action=action, cost=cost, comparable=len(good),
                        missing=len(matched) - len(good), triggered=int(good[flag].sum()), filled=int(made.sum()),
                        mean=float(net.mean()) if len(net) else None, per_fill=float(net[made].mean()) if made.any() else None))
    return pd.DataFrame(results)


def analyze():
    ledger = replay()
    ledger.to_csv(HERE / "price_signals.csv", index=False, float_format="%.8f")
    expected = {}
    for (symbol, mode, minutes, portion), part in ledger.groupby(["symbol", "mode", "minutes", "portion"]):
        signals = {str(int((d.checkpoint - STEP).timestamp() * 1000)): 1 if d.strong else 2
                   for d in part[part.strong | part.weak].itertuples()}
        expected.setdefault(symbol, {}).setdefault(mode, {})[f"{minutes}-{portion}"] = signals
    (HERE / "cache").mkdir(exist_ok=True)
    (HERE / "cache" / "checkpoints.json").write_text(json.dumps(expected), encoding="utf-8")
    metrics, perf, rolling = [], [], []
    for name, (first, last) in PERIODS.items():
        metrics.append(statistics(ledger, first, last).assign(period=name))
        perf.append(execution(ledger, first, last).assign(period=name))
        if not name.startswith("2026-"):
            continue
        past = [d for d in SETTLED if d < first][-63:]
        improvement, winner = rank(statistics(ledger, past[0], past[-1]))
        if winner is None:
            rolling.append(dict(month=name, first=past[0], last=past[-1], qualified=False))
            continue
        m, f = winner
        forward = metrics[-1].query("mode == 'pre' and minutes == @m and portion == @f")
        for row in forward.itertuples():
            rolling.append(dict(month=name, first=past[0], last=past[-1], train_min_delta=improvement,
                minutes=m, portion=f, qualified=improvement > 0, symbol=row.symbol, leg=row.leg, n=row.n,
                flags=getattr(row, "flags"), hits=row.hits, delta_ba=row.delta_ba))
    metrics, perf = pd.concat(metrics), pd.concat(perf)
    metrics.to_csv(HERE / "price_scores.csv", index=False, float_format="%.8f")
    perf.to_csv(HERE / "execution.csv", index=False, float_format="%.8f")
    pd.DataFrame(rolling).to_csv(HERE / "walk_forward.csv", index=False, float_format="%.8f")
    improvement, winner = rank(metrics[metrics.period == "design"])
    diagnostic = {}
    economics = {}
    if winner:
        m, f = winner
        for name in ("forward", "recent63"):
            selected = metrics.query("mode == 'pre' and minutes == @m and portion == @f and period == @name")
            diagnostic[name] = bool(len(selected) == 4 and (selected.delta_ba > 0).all() and
                                    (name == "recent63" or (selected["flags"] >= 10).all()))
            cost = .10 if name == "forward" else .30
            values = perf.query("mode == 'pre' and minutes == @m and portion == @f and period == @name and cost == @cost")
            for act, part in values.groupby("action"):
                p = part.pivot(index="symbol", columns="strategy", values="mean")
                side = "strong" if act == "entry" else "weak"
                economics.setdefault(act, {})[name] = bool(len(p) == 2 and (p[side] > 0).all() and (p[side] > p["base_" + side]).all())
    passed = bool(winner and improvement > 0 and all(diagnostic.values()) and
                  all(economics["entry"].values()) and any(all(v.values()) for k, v in economics.items() if k != "entry"))
    return dict(candidate=winner, design_min_delta=improvement, diagnostic=diagnostic, economics=economics, passed=passed)


if __name__ == "__main__":
    import argparse
    import news

    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-example", action="store_true")
    args = parser.parse_args()
    example = closing_case(args.fetch_example)
    summary = dict(news=news.analyze(), prices=analyze(), closing_example=example, recent_recoveries=recent_recoveries(example))
    plot_news_days()
    (HERE / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
