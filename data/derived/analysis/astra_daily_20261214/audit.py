"""Repeatable cross-checks for the frozen research, including cut-and-recompute causality tests."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from market import (
    HERE,
    PRIOR,
    MONDAY,
    OCT,
    MIN,
    DAY,
    END,
    WIN,
    prior,
    read,
    write_json,
    save,
    chart,
    extend,
    tradable,
    kst,
    et,
)
from rules import Engine, BASE, metrics
from blind import snapshots, row_at
from forecasts import predictions, locked
from warning import observations, facts
from danger import review_inputs
from grid import read_picks, trial_sets, stream
from stops import alternatives, score, parts, STOPS
from holdout import CUT, OPEN, CLOSE, LAST, register, get_tape
from forecasts import MODELS, classify
from gbrc import manifest
from pinned import PROOF, verify_v3


def clip(m, t):
    """Erase future price, volume and aggregate price rows, retaining the exchange calendar."""
    c = copy.copy(m)
    i = m.ends.searchsorted(t, "right")
    for k in [*"tohlcv", "ends", "wall", "rth", "auction", "ok", "feed"]:
        setattr(c, k, getattr(m, k)[:i].copy())
    c.n = i
    c.available = m.available[m.available < i]
    k = m.dates.searchsorted(t, "left")
    c.dates, c.daily, c.ema = m.dates[:k], m.daily[:k], m.ema[:k]
    assert c.ends[-1] <= t
    return c


def prefixes(m, df, warning):
    mm = extend(m, read("before_open.csv"))
    all_times = sorted(set(df.cutoff) | set(warning.cutoff))
    n = 0
    alert = {v.t: v for v in Engine(m).candidates(BASE)}
    for i, t in enumerate(all_times):
        x = clip(mm, t)
        z = chart(x)
        for row in df[df.cutoff == t].itertuples():
            result = row_at(x, z, row.kind, t)
            for key in ("id", "ready", "last_trade_min_end", "last_bar_end"):
                assert result[key] == getattr(row, key)
            assert json.loads(result["packet"]) == json.loads(row.packet), row.id
            n += 1
        for w in warning[warning.cutoff == t].itertuples():
            a = alert[w.plan]
            assert facts(x, z, a.i, w.cutoff, a.risk) == json.loads(w.packet), w.id
            n += 1
        if i % 80 == 0:
            print("prefix bars", i, len(all_times), flush=True)
    assert n == len(df) + len(warning)
    return dict(cutoffs=len(all_times), packets=n)


def locks():
    records = {}
    for path in sorted(HERE.glob("*_manifest.json")):
        m = verify_v3() if path == PROOF else manifest.verify(path)
        assert all(not Path(x["path"]).is_absolute() for x in m["files"])
        hashed = "\n".join(v["path"] + " " + v["sha256"] for v in m["files"])
        assert hashlib.sha256(hashed.encode()).hexdigest() == m["combined_sha256"]
        records[path.name] = manifest.sha12(m)
    return records


def indicators(e):
    m = e.m
    prepare = prior.prepare(m, e.z, "70")
    events = e.candidates(BASE)
    assert len(prepare) == len(events) == 309
    for (t, i, j, s, g), ev in zip(prepare, events):
        assert (t, i, j) == (ev.t, ev.i, ev.j)
        assert np.isclose(s, m.o[ev.i] - 1.5 * ev.risk) and np.isclose(g, m.o[ev.i] + 4.5 * ev.risk)
    official = prior.fill(m, prepare, "15m_70", False)
    trades = e.simulate(BASE)
    assert len(trades) == len(official) == 158
    assert [(x.entry, x.exit, x.sold, x.why) for x in trades] == [
        (x.entry, x.exit, x.sold, x.why) for x in official
    ]
    prev = pd.read_csv(PRIOR / "minute_daily.csv")
    np.testing.assert_allclose(e.daily(trades), prev.SOXS_lag1_15m_70, rtol=1e-9, atol=1e-11)
    reg = prior.fill(m, prepare, "15m_70", True)
    assert [(x.entry, x.exit) for x in reg] == [
        (x.entry, x.exit) for x in e.simulate(BASE, regular=True)
    ]
    assert np.all((e.long.sum(axis=1) == e.z.long) & (e.short.sum(axis=1) == e.z.short))
    filled = alternatives(e)
    out = pd.DataFrame(score(filled))
    np.testing.assert_allclose(
        out.iloc[:, 1:].values.astype(float),
        read("stop_summary.csv").iloc[:, 1:].values.astype(float),
        rtol=1e-9,
        atol=1e-10,
        equal_nan=True,
    )
    return dict(
        eligible=len(events),
        trades=len(trades),
        days=len(prev),
        stops=int((filled.why == "stop").sum()),
    )


def audit_ledger(m):
    count = 0
    files = 0
    for path in HERE.glob("*_ledger.csv"):
        if path.name.startswith("extra"):
            continue
        data = read(path.name)
        for _, g in data.groupby("book"):
            assert (
                (g.plan <= g.entry).all()
                and (g.entry < g.exit).all()
                and tradable(g.entry.to_numpy()).all()
            )
            assert np.all(g.exit.values[:-1] <= g.plan.values[1:])
            pos = g.exit <= END
            sold = np.where(pos, g.sold, m.mark(END))
            np.testing.assert_allclose(sold / g.paid - 1, g.ret, atol=1e-9)
            assert (g.plan_kst == g.plan.map(kst)).all()
            count += len(g)
        files += 1
    return dict(ledgers=files, trades=count)


def select_tests(e):
    original = read("grid.csv").set_index("tag")
    p = read_picks()
    allsets = trial_sets()
    n = 0
    assert len(original) == 6126 and original.index.is_unique
    for group, configs in allsets.items():
        g = original.loc[[s.tag for s in configs]]
        sel = p[group]
        assert g.q3_cum.round(11).idxmax() == sel["fixed"]
        assert g.floor.round(11).idxmax() == sel["robust"]
        assert (
            list(g.q3_cum.round(11).sort_values(ascending=False, kind="stable").index[:5])
            == sel["five"]
        )
        for k in (10, 11, 12):
            assert g[f"t{k}_cum"].round(11).idxmax() == sel["rolling"][k - 10]
        for mode in ("fixed", "rolling", "hindsight", "robust"):
            xs = stream(e, sel, mode)
            z = read("forward.csv")
            for win, (a, b) in WIN.items():
                if a < OCT:
                    continue
                obs = z[(z.group == group) & (z.rule == mode) & (z.window == win)].iloc[0]
                values = metrics(e.m, xs, a, b)
                for col in ("n", "cum", "cost25", "mdd", "pending"):
                    assert np.isclose(values[col], obs[col], atol=1e-9)
                    n += 1
    dd = read("adapt_selection.csv")
    assert np.all(dd.learn_end <= dd.from_t)
    if (HERE / "lookback_detail.csv").exists():
        raw = read("lookback_detail.csv")
        z = read("mean_lookback.csv")
        for x in z.itertuples():
            compare = raw[(raw.group == x.group) & (raw.window == x.window) & (raw.case == x.case)]
            assert len(compare) == 3 and abs(compare["cum"].mean() - x.cum) < 1e-9
    return dict(grid=len(original), forward_values=n, decisions=len(dd))


def check_calls(e, snap):
    daily, signals = locked()
    pred = predictions(e.m, snap)
    for col in ("logit", "freq", "training", "last_label"):
        np.testing.assert_allclose(pred[col], daily[col], atol=1e-8)
    truth = read("daily_outcomes.csv")
    assert len(truth) == 113 and (truth.exit < MONDAY).all()
    assert (truth.cutoff + 5 * MIN <= truth.entry).all() and (
        truth.cutoff + 570 * MIN == truth.exit
    ).all()
    np.testing.assert_allclose(truth.sold / truth.paid - 1, truth.ret, atol=1e-9)
    assert (signals.cutoff < END).all() and len(signals) == 311
    for trial in ("gemma_daily", "gemma_signal", "risk_calls", "warning_gemma"):
        z = read(trial + ".csv")
        assert (
            z.id.is_unique
            and z.sha256.is_unique
            and (
                pd.to_datetime(z.created, utc=True).astype("datetime64[ns, UTC]").astype("int64")
                < CUT
            ).all()
        )
    v = read("regret_calls.csv")
    assert (v.last_label < v.cutoff).all()
    d = read("ai_accounts.csv")
    for u in read("placebo.csv").itertuples():
        if u.model != "risk":
            x = d[(d.group == u.model) & (d.rule == "stop") & (d.window == u.window)].iloc[0]
            assert abs(u.cum - x.cum) < 1e-9
    a = read("ai_ledger.csv")
    assert (
        a[a.book == "trigger_gate"].entry.to_numpy() == a[a.book == "base_base"].entry.to_numpy()
    ).all()
    return dict(graded=len(truth), forecast_signals=len(signals), predictions=len(daily))


def day_sensitivity():
    """Hold every forecast fixed. Drop one grading day at a time without retraining."""
    day = read("daily_outcomes.csv")
    z = day[day.cutoff >= OCT].reset_index(drop=True)
    q = (1 + z.ret).to_numpy()
    omit = int(q.argmin())
    daily = q.prod() / q - 1
    y = read("ai_accounts.csv").query("window=='Q4' and rule=='direct'").set_index("group")
    found = {}
    for key in ("chat", "gemma", "logit", "hour", "score", "always"):
        wealth = np.where(z[key] >= 55, q, 1)
        no_one = wealth.prod() / wealth - 1
        assert abs(wealth.prod() - 1 - y.loc[key, "cum"]) < 1e-9
        found[key] = dict(
            ex_worst=float(no_one[omit]),
            better=int((no_one > daily + 1e-10).sum()),
            min_gap=float((no_one - daily).min()),
            max_gap=float((no_one - daily).max()),
        )
    return dict(
        n=len(z), worst=z.start.iloc[omit], worst_return=float(z.ret.iloc[omit]), results=found
    )


def verify_bids(m):
    """Reconstruct stop/limit eligibility from quote summaries, independently of the candidate builder."""
    from quotes import scale_at

    columns = read("bid_minutes.csv")
    bars = columns.set_index("t")
    factors = dict(zip(columns.t, scale_at(HERE / "splits.csv", columns.t.to_numpy())))
    trials = read("bid_candidates.csv")
    assert set(trials["case"]) == {"confirmed", "next"} and not trials.fallback.sum()
    assert not trials.duplicated(["case", "sl", "plan"]).any()
    for d in trials.itertuples():
        if d.why in ("open", "close"):
            continue
        t = d.minute
        i = m.t.searchsorted(t)
        assert m.t[i] == t and t > d.entry
        q = bars.loc[t]
        assert q.n > 0 and q.feed == m.feed[i]
        f = factors[t]
        if d.why == "target":
            assert t + MIN == d.exit and q.high * f >= d.goal - 1e-8
            assert m.h[i] >= d.goal * 1.0002 - 1e-8 and abs(d.sold - d.goal) < 1e-7
        elif d.why == "stop" and d.case == "confirmed":
            levels = np.array(json.loads(q.lows)) * f
            hit = np.flatnonzero(levels <= d.stop + 1e-8)
            assert t + MIN == d.exit and len(hit) and m.l[i] <= d.stop + 1e-8
            assert abs(min(d.stop, m.o[i], levels[hit[0]]) - d.sold) < 1e-7
        else:
            assert t == d.exit and d.why in ("opposite", "stop") and abs(q.bid * f - d.sold) < 1e-7
            if d.why == "stop":
                assert m.ends[i - 1] == t and m.l[i - 1] <= d.stop + 1e-8
    result = read("bid_accounts.csv")
    practical = read("bid_ledger.csv")
    for z in result.itertuples():
        if pd.isna(z.n):
            continue
        a, b = WIN[z.window]
        g = practical[
            (practical.book == z.case + "_" + z.group)
            & practical.entry.between(a, b, inclusive="left")
        ]
        assert len(g) == z.n
        prices = np.where(g.exit > b, m.mark(b), g.sold)
        assert abs(np.prod(prices / g.paid.to_numpy()) - 1 - z.cum) < 1e-7
    return dict(
        minutes=len(columns),
        with_quotes=int((columns.n > 0).sum()),
        valid=int(columns.n.sum()),
        candidates=len(trials),
        realizations=len(practical),
        fallback=int(trials.fallback.sum()),
    )


def verify_prices(data, rows, forecasts, ends):
    """Compare the saved predictions with raw boundary prices independently of the engine."""
    px = data.set_index("t").o
    starts = [MONDAY + 5 * MIN, CUT]
    assert rows.shape[0] == len(starts) * len(ends) * len(MODELS)
    table = rows.set_index(["model", "start", "end"])
    assert table.index.is_unique
    for start in starts:
        for end in ends:
            move = px[end] / px[start] - 1
            for model in MODELS:
                y = table.loc[(model, kst(start), kst(end))]
                up = forecasts[model]
                decision = classify(up)
                hit = float(np.sign(move) == decision) if decision and move else np.nan
                assert bool(y.prospective) == (start == CUT)
                np.testing.assert_allclose(
                    [y.paid, y.sold, y.up, y.decision, y.correct, y.actual, y.account],
                    [px[start], px[end], up, decision, hit, move, move if decision == 1 else 0],
                    rtol=1e-9,
                    atol=1e-11,
                    equal_nan=True,
                )


def scan(e, event, sl):
    """Independent chronological stop checker. Includes only minutes before an opposite sale."""
    m = e.m
    px = m.o[event.i]
    floor = px - sl * event.risk if sl else -np.inf
    limit = px + BASE.tp * event.risk
    for j in range(event.i + 1, event.j):
        if m.t[j] >= e.end:
            break
        o = m.o[j]
        if o <= floor or o >= limit * 1.0002:
            return m.ends[j], o, "stop" if o <= floor else "target"
        if m.l[j] <= floor:
            return m.ends[j], floor, "stop"
        if m.h[j] >= limit * 1.0002:
            return m.ends[j], limit, "target"
    if event.j < m.n and m.t[event.j] < e.end:
        return m.t[event.j], m.o[event.j], "opposite"
    return None, m.mark(e.end), "open"


def contrast(e, lo, *, prefix=False):
    """Pair each original entry, not just the trades that we know have been stopped."""
    events = {a.t: a for a in e.candidates(BASE) if a.t >= lo}
    details = []
    for tx in e.simulate(BASE, lo=lo):
        v = events[tx.plan]
        if prefix:
            # Reconstruct the indicator using nothing later than the decision itself.
            known = chart(clip(e.m, tx.plan)).loc[tx.plan]
            assert known.buy and np.isclose(known.atr, v.risk)
        row = parts(e, tx, v)
        for key, width in STOPS.items():
            end, price, reason = scan(e, v, width)
            start = "" if key == "base" else key + "_"
            assert row[start + "why"] == reason
            captured = row[start + "exit"]
            if end is None:
                assert captured > e.end
            else:
                assert captured == end
            field = "actual" if key == "base" else key
            assert abs(row[field] - (price / tx.paid - 1)) < 1e-10
        details.append(row)
    return pd.DataFrame(details, columns=alternatives_columns()), len(events)


def alternatives_columns():
    # If there were no entries, still publish a valid table with the same definitions.
    cols = read("stop_decisions.csv").columns.tolist()
    return cols[: cols.index("chat")]


def verify_day():
    day, plan = register()
    assert plan["after"] == CUT and plan["horizon"] == OPEN
    if not (HERE / "extra_open.csv").is_file():
        return {"graded": False}
    early = read("extra_open.csv")
    today = day[day.cutoff == MONDAY].iloc[0]
    px = read("open_prices.csv")
    verify_prices(px, early, today, [OPEN])
    assert set(early.end_et) == {et(OPEN)}
    assert (early[early.prospective].start_et == et(CUT)).all()
    if not (HERE / "extra_direction.csv").exists():
        return {"graded": "open"}
    y = read("extra_direction.csv")
    verify_prices(pd.concat([px, read("finish_prices.csv")]), y, today, [OPEN, CLOSE])
    pd.testing.assert_frame_equal(
        early, y[y.end_et == et(OPEN)].reset_index(drop=True), check_exact=True, check_dtype=False
    )
    assert (read("open_prices.csv").t < read("finish_prices.csv").t.iloc[0]).all()
    explicit = read("extra_ledger.csv")
    expected = read("extra_day.csv")
    assert expected.rule.is_unique and len(expected) == len(plan["rules"]) + 12
    for u in expected.itertuples():
        z = explicit[explicit.rule == u.rule]
        assert len(z) == u.n and abs(np.prod(1 + z.ret.to_numpy(float)) - 1 - u.cum) < 1e-9
    m = get_tape(True)
    e = Engine(m, peers=False, end=LAST)
    matched, eligible = contrast(e, CUT, prefix=True)
    original = explicit[explicit.rule == "base"]
    assert original.entry.tolist() == matched.start.tolist()
    np.testing.assert_allclose(
        original.ret.to_numpy(float), matched.actual.to_numpy(float), atol=1e-10
    )
    if (HERE / "carry_manifest.json").is_file():
        # Do not overwrite evidence used to make the later, time-stamped call.
        assert (
            matched.to_csv(index=False, lineterminator="\n", float_format="%.13g").encode()
            == (HERE / "extra_pairs.csv").read_bytes()
        )
    else:
        save(matched, "extra_pairs.csv")
    return {
        "graded": "complete",
        "eligible": eligible,
        "entries": len(matched),
        "stops": int((matched.why == "stop").sum()),
        "comparisons": len(matched) * len(STOPS),
        "rule_accounts": len(expected),
        "bars": len(read("open_prices.csv")) + len(read("finish_prices.csv")),
    }


def warning_reach(e, pairs):
    """Attribute the existing choices to each entry without altering any choice or fitting a rule."""
    m = e.m
    decisions = read("warning_outcomes.csv").query("delay == 1").set_index("plan")
    live = read("warning_ledger.csv").query("book == 'chat_1'").set_index("plan")
    seen, cases = {}, []
    event = {s.t: s for s in e.candidates(BASE)}
    assert decisions.index.is_unique and live.index.is_unique
    for x in pairs.sort_values("entry").itertuples():
        v = event[x.plan]
        span = slice(v.i + 1, m.ends.searchsorted(min(x.exit, END)))
        hit = m.c[span] <= x.paid - 0.75 * v.risk
        eligible = m.ends[span][hit & tradable(m.ends[span])]
        status = "hours" if hit.any() else "no_close"
        prev = cut = choice = ""
        ret = x.actual
        if len(eligible):
            t = int(eligible[0])
            cut = kst(t)
            day = (t + 540 * MIN) // DAY
            if day in seen:
                prev = seen[day]
                status = "used"
            else:
                seen[day] = cut
                row = decisions.loc[x.plan]
                assert row.cutoff == t and abs(row.original - x.actual) < 1e-9
                status = "ready" if row.ready else "late"
                if row.ready:
                    choice, ret = row.chat, row.chat_value
                    same = dict(KEEP=x.actual, EXIT=row.early, WIDEN=x.wide)
                    assert abs(same[choice] - ret) < 1e-9
        assert (x.plan in decisions.index) == (status in ("ready", "late"))
        kind = x.why
        if kind == "stop":
            kind = "would_win" if x.off > 0 else "saved" if x.off < x.actual else "smaller"
        taken = x.plan in live.index
        if taken:
            assert abs(live.loc[x.plan].ret - ret) < 1e-9
        cases.append(
            dict(
                plan=x.plan,
                entry=x.entry,
                start=x.start,
                original=x.actual,
                why=x.why,
                off=x.off,
                outcome=kind,
                first_eligible=cut,
                previous_warning=prev,
                status=status,
                choice=choice,
                wide=x.wide,
                same_entry=ret,
                in_account=taken,
            )
        )
    assert len(seen) == len(decisions) == 65
    rows = pd.DataFrame(cases)
    result = {}
    for key in ("Q3", "Q4", "M12", "H2"):
        lo, hi = WIN[key]
        frame = rows[rows.entry.between(lo, hi, inclusive="left") & (rows.why == "stop")]
        result[key] = {}
        for name in ("would_win", "smaller", "saved"):
            group = frame[frame.outcome == name]
            ready = group[group.status == "ready"]
            summary = {
                k: int((group.status == k).sum())
                for k in ("used", "no_close", "hours", "late", "ready")
            }
            assert sum(summary.values()) == len(group)
            result[key][name] = dict(
                n=len(group),
                **summary,
                **{k: int((ready.choice == k).sum()) for k in ("EXIT", "KEEP", "WIDEN")},
                profits=int((ready.same_entry > 0).sum()),
                if_wide=int((ready.wide > 0).sum()),
                better=int((ready.same_entry > ready.original + 1e-9).sum()),
                worse=int((ready.same_entry < ready.original - 1e-9).sum()),
                in_account=int(ready.in_account.sum()),
            )
    save(rows, "warning_reach.csv")
    return result


def verify_resume(e):
    """Compare resuming the same entry against the original uncut ledger, without fitting."""
    from carry import grade
    from stops import pair

    m = e.m
    events = {v.t: v for v in e.candidates(BASE)}
    expected = read("stop_decisions.csv").set_index("plan")
    checked = 0
    for x in e.simulate(BASE):
        i = m.t.searchsorted(x.entry + 44 * MIN)
        if i == m.n or m.t[i] >= min(x.exit, END) or m.t[i] - x.entry > 60 * MIN:
            continue
        v = events[x.plan]
        before = {}
        for name, width in STOPS.items():
            early = pair(e, v, width)
            if early.exit <= m.t[i]:
                before[name] = early.ret(m)
        result = grade(m, m.t[i], END, x, v, before)
        row = expected.loc[x.plan]
        for k in STOPS:
            value = row.actual if k == "base" else row[k]
            assert abs(result["variants"][k]["ret"] - value) < 1e-9
        checked += 1
    assert checked == 118
    return dict(positions=checked, variants=checked * len(STOPS))


def run(complete):
    rec = {"inputs": locks()}
    snap = snapshots()
    m = prior.tape("SOXS")
    e = Engine(m)
    rec["market"] = indicators(e)
    pairs, signals = contrast(e, WIN["H2"][0])
    assert len(pairs) == 158 and signals == 309
    rec["market"]["single_entry_variants"] = len(pairs) * len(STOPS)
    rec["warning_reach"] = warning_reach(e, pairs)
    rec["timing"] = check_calls(e, snap)
    rec["drop_one"] = day_sensitivity()
    if (HERE / "bid_manifest.json").exists():
        rec["bids"] = verify_bids(m)
    rec["search"] = select_tests(e)
    rec["ledger"] = audit_ledger(m)
    warning = review_inputs()
    same = observations(e)
    pd.testing.assert_frame_equal(
        same, warning.sort_values("id")[same.columns].reset_index(drop=True)
    )
    assert not ((warning.cutoff + 540 * MIN) // DAY).duplicated().any()
    rec["extra"] = verify_day()
    if (HERE / "carry_manifest.json").is_file():
        from carry import verify_results
        from case_quotes import check as quote_check

        rec["carry"] = verify_results()
        if complete:
            rec["carry"]["historical_replay"] = verify_resume(e)
        for label in ("start", "end"):
            if (HERE / f"case_{label}_manifest.json").is_file():
                _, count, obs = quote_check(label)
                rec["carry"]["quotes_" + label] = {"minutes": count, "observations": obs}
    if complete:
        rec["prefix"] = prefixes(m, snap, warning)
        write_json(rec, "checks.json")
    print(rec)


if __name__ == "__main__":
    run("--full" in sys.argv)
