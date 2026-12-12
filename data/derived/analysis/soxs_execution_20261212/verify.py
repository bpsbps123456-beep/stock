"""중간 CSV가 아닌 분봉에서 1분 지연 본값과 필터 선택을 별도 순차 계산한다. py -B verify.py"""

from types import SimpleNamespace
import argparse
import hashlib
import json
import re
import unittest

import numpy as np
import pandas as pd

from sources import ET, KST, JUL, END, INF, MIN, RULES, WINDOWS, RESULTS, inputs, scratch, Tape, stamp, tradable
from replay import FILTERS, Trade, resolve, book


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv", float_precision="round_trip")


def permitted(t):
    return pd.Timestamp(int(t), tz="UTC").tz_convert(KST).hour >= 8


def independent(d, m):
    """반복문으로 분봉 하나씩 검사한다. 벡터화된 청산·자리 점유 함수에 의존하지 않는다."""
    ready = dict.fromkeys(RULES, 0)
    ids, data = [], {}
    for x in d.itertuples():
        r = x.rule
        if not permitted(x.entry):
            continue
        i = int(m.t.searchsorted(x.entry, "right"))
        while i < m.n and not m.ok[i]:
            i += 1
        if i == m.n:
            continue
        t = int(m.t[i])
        if t - x.entry > 5 * MIN or not permitted(t) or t >= x.exit:
            continue
        px = m.o[i]
        auctions = m.closes[m.closes > t]
        if r == "gap":
            leave = pd.Timestamp(t, tz="UTC").tz_convert(ET).replace(hour=9, minute=45).value
            j = m.t.searchsorted(leave) - 1
            assert m.t[j] + MIN == leave
            value = m.c[j]
        else:
            cap = int(auctions[0 if r == "day" else 1])
            leave, value = INF, m.c[-1]
            if cap < END:
                j = int(m.t.searchsorted(cap))
                leave, value = cap, m.o[j] if m.t[j] == cap else m.c[j - 1]
            if r != "day":
                target = px * (1.05 if r == "r1" else 1.02)
                trigger = target if r == "low" else target * 1.0002
                floor = px * ({"low": 0.9, "r1": 0.95, "b50": 0}[r])
                for j in range(i + 1, m.n):
                    if m.t[j] >= cap:
                        break
                    if r == "r1" and m.t[j] < t + 5 * MIN:
                        continue
                    hi, lo, at = m.h[j], m.l[j], int(m.ends[j])
                    if r == "low" and not m.rth_at(m.t[j]):
                        if m.t[j] != auctions[0]:
                            continue
                        hi = lo = m.o[j]
                        at = int(m.t[j])
                    if lo <= floor:
                        leave, value = at, min(m.o[j], floor)
                        break
                    if hi >= trigger:
                        leave, value = at, (target if r == "b50" else max(m.o[j], target))
                        break
        data[x.id] = (r, x.entry, t, leave, px, value / px - 1)
        if x.entry >= ready[r]:
            ids.append(x.id)
            ready[r] = leave
    return ids, data


def check_training(data, info):
    got = read("train")
    for key, table in got.groupby(["rule", "start", "end", "window"]):
        r, a, b, win = key
        stats = {}
        for f in FILTERS:
            free, n, nav = 0, 0, 1.0
            for i, (rule, t, e, v, px, ret) in data.items():
                if rule != r or t < a or t < free or e >= b or not info.at[i, f]:
                    continue
                free = v
                if v < b:
                    n += 1
                    nav *= 1 + ret
            stats[f] = (n, nav - 1)
        eligible = [f for f in FILTERS if stats[f][0] >= 5 and 2 * stats[f][0] >= stats["all"][0]]
        name = max(eligible, key=lambda f: round(stats[f][1], 12)) if eligible else "all"
        assert table.loc[table.selected, "screen"].tolist() == [name], key
        for x in table.itertuples():
            n, perf = stats[x.screen]
            assert n == x.n and abs(perf - x.cum) < 1e-9
            assert (x.screen in eligible) == x.eligible
    assert len(got) == 225
    return len(got)


def check_events(d, info, x, m):
    for z in d.itertuples():
        row = info.loc[z.id]
        t = z.entry
        on = d[(d.entry < t) & (t < d.exit)]
        names = sorted(on.rule.tolist())
        assert row.n_other == len(on) and row.agree == bool(names) and row.alone != row.agree
        assert "|".join(names) == (row.other if pd.notna(row.other) else "")
        last = m.c[m.t.searchsorted(t) - 1]
        assert row.red == int((on.entry_px > last).sum()) and row.no_red == (row.red == 0)
        j = x.dates.searchsorted(t) - 1
        assert row.known_day == x.dates[j] < t and row.ema == (x.daily[j] < x.ema[j])
        assert row.down5 == (x.daily[j] < x.daily[j - 5])
        assert row.avoid_up == (x.daily[j] <= x.ema[j] or x.daily[j] <= x.daily[j - 5])
        a, b = x.t.searchsorted([t - 60 * MIN, t]) - 1
        fresh = t - x.t[b] <= 6 * MIN and t - x.t[a] <= 66 * MIN
        assert row.down60 == (fresh and x.c[b] < x.c[a])
        assert row.both == (row.down60 and row.avoid_up)
        assert bool(row.kst_ok) == permitted(t)
    return len(d)


def check_export():
    n = 0
    for prefix, source in (("", "execution"), ("access_", "access"), ("alert_", "alert_execution")):
        trades = read(prefix + "ledger")
        for x in read(source).itertuples():
            z = trades[(trades.scenario == x.scenario) & (trades.rule == x.rule)].sort_values("entry")
            assert not z.id.duplicated().any()
            if x.scenario != "chart":
                assert z.entry.map(permitted).all()
                if x.scenario.startswith(("notice", "preview", "manual")):
                    assert z.loc[z.exit != INF, "exit"].map(permitted).all()
            assert (z.exit.values[:-1] <= z.plan.values[1:]).all()
            a, b = WINDOWS[x.window]
            z = z[(z.entry >= a) & (z.entry < b)]
            assert len(z) == x.n and (z.exit > b).sum() == x.pending
            if b == END:
                assert abs((1 + z.ret).prod() - 1 - x.cum) < 1e-8
                assert abs((1 + z.loc[z.exit.between(a, b), "ret"]).prod() - 1 - x.closed) < 1e-8
            n += 1
    assert n == (60 + 16 + 16) * 12
    return n


def check_daily():
    series = {}
    for file in ("daily", "daily_stress", "daily_alerts", "daily_rearm", "daily_confirmation"):
        data = read(file).set_index("session")
        assert len(data) == 115 and data.index.is_unique and data.index.is_monotonic_increasing
        assert data.index[0] == "2026-07-01" and data.index[-1] == "2026-12-11"
        assert not data.isna().any().any() and (data > -1).all().all()
        for k, v in ((data + 1).prod() - 1).items():
            assert k not in series
            series[k] = v
    assert len(series) == 157
    expected = {}
    for file in ("screens", "execution", "access", "alert_execution", "rearm", "confirmation"):
        for row in read(file).query("window == 'h2'").itertuples():
            if file == "screens":
                k = row.rule + "_" + row.screen
            elif file == "confirmation":
                if row.mode == "lag1" and row.decision in ("all", "once"):
                    continue
                k = "_".join((row.rule, row.mode, row.decision))
            elif file == "rearm":
                k = "_".join(("new", row.rule, row.screen, row.scenario))
            else:
                if row.scenario in ("lag1", "chart"):
                    continue
                k = row.rule + "_" + row.scenario
            assert k not in expected
            expected[k] = row.new_cum if file == "rearm" else row.cum
    assert set(expected) == set(series)
    for k, v in expected.items():
        assert abs(series[k] - v) < 1e-8, (k, v, series[k])
    return len(series)


def confirm_ledgers(m):
    count = 0
    for src, aggregates, keys, attrs in (
        ("rearm_ledger", "rearm", ["rule", "scenario", "screen"], ["rule", "scenario", "screen"]),
        ("confirmation_ledger", "confirmation", ["rule", "scenario", "decision"], ["rule", "mode", "decision"]),
    ):
        groups = {k: z.sort_values("entry") for k, z in read(src).groupby(keys)}
        for r in read(aggregates).itertuples():
            key = tuple(getattr(r, k) for k in attrs)
            ledger = groups[key]
            assert (ledger.exit.values[:-1] <= ledger.plan.values[1:]).all() and ledger.id.is_unique
            a, b = WINDOWS[r.window]
            z = ledger[(ledger.entry >= a) & (ledger.entry < b)]
            sold = np.where(z.exit <= b, z.exit_px, m.c[m.t.searchsorted(b) - 1])
            ret = sold / z.entry_px.to_numpy() - 1
            prefix = "new_" if src == "rearm_ledger" else ""
            assert getattr(r, prefix + "n") == len(z)
            assert getattr(r, prefix + "pending") == sum(z.exit > b)
            assert abs(getattr(r, prefix + "cum") - ((1 + ret).prod() - 1)) < 1e-8
            count += 1
    return count


def check_phases(info, m, lev):
    labels = read("soxl_prior").set_index("id")
    assert labels.index.equals(info.index)
    h2 = np.flatnonzero(lev.dates >= JUL)
    for row in info.itertuples():
        q = labels.loc[row.Index]
        use = h2[lev.dates[h2] < row.plan]
        if len(use) < 21:
            assert q.phase == "warmup" and pd.isna(q.ret20)
            continue
        first, last = use[-21], use[-1]
        assert JUL <= q.before == lev.dates[first] < q.known == lev.dates[last] < row.plan
        delta = lev.daily[last] / lev.daily[first] - 1
        assert abs(delta - q.ret20) < 1e-9 and q.phase == ("up" if delta > 0 else "flat_down")
    # 분봉 평가 경로를 호출하지 않고 각 기준 시각까지의 실현값과 미청산 1건을 직접 계산한다.
    fixed = read("ledger")
    book = pd.concat(
        [
            fixed[fixed.scenario.isin(["lag1", "regular"])],
            read("alert_ledger").query("scenario=='notice_quote'"),
        ]
    )
    chunks = read("leave_block")
    results = {}
    for (name, rule), group in book.groupby(["scenario", "rule"]):
        assert group.entry.ge(JUL).all()
        times = np.r_[JUL, WINDOWS["q4"][0], lev.dates[h2], END]
        gains = np.ones(len(times))
        marks = m.c[np.searchsorted(m.t, times) - 1]
        for z in group.itertuples():
            gains *= np.where(times >= z.exit, 1 + z.ret, np.where(times > z.entry, marks / z.entry_px, 1))
        results[name, rule] = dict(zip(times, gains))
    for name in book.scenario.unique():
        results[name, "split"] = {t: np.mean([results[name, r][t] for r in RULES]) for t in times}
    for item in chunks.itertuples():
        a, b = WINDOWS[item.window]
        prices = results[item.scenario, item.rule]
        x, y = stamp("10-29 16:00"), stamp("11-20 16:00")
        base = prices[b] / prices[a]
        assert abs(item.carry - base + 1) < 1e-8 and item.length == 16
        assert abs(item.ex_crash - (base * prices[x] / prices[y] - 1)) < 1e-8
        steps = [prices[t] for t in lev.dates[h2] if a <= t < b]
        left_out = [base * v / u - 1 for v, u in zip(steps, steps[16:])]
        assert item.tests == len(left_out) and abs(item.ex_mean - np.mean(left_out)) < 1e-8
        assert abs(item.ex_worst - min(left_out)) < 1e-8
    return len(chunks)


def check_pairs():
    data = read("matched_pairs")
    a, b = [pd.to_datetime(data[k], utc=True).dt.tz_convert(ET) for k in ("entry", "control")]
    assert (a.dt.hour == b.dt.hour).all() and (a.dt.minute == b.dt.minute).all()
    da, db = [
        d.dt.tz_localize(None).dt.normalize() + pd.to_timedelta((d.dt.hour >= 20).astype(int), unit="D")
        for d in (a, b)
    ]
    assert (da != db).all() and (da.dt.month == db.dt.month).all()
    assert not data.duplicated(["rule", "id", "control"]).any()
    for row in read("matched").itertuples():
        start, end = WINDOWS[row.window]
        u = data[
            (data.rule == row.rule)
            & (data.entry >= start)
            & (data.control >= start)
            & (data.actual_cap <= end)
            & (data.control_cap <= end)
        ]
        events = (u.actual - u.counter).groupby(u.id).mean()
        assert len(u) == row.comparators and len(events) == row.n and abs(events.mean() - row.excess) < 1e-9
    return len(data)


def check_ticks(temp):
    from gbrc import manifest

    for name in ("quotes", "bids", "prints", "outliers"):
        manifest.verify(RESULTS.parent / f"{name}_manifest.json", temp)
    p = temp / "quotes"
    split = pd.read_csv(p / "factors.csv", index_col=0)
    # 원자료 일별 분할 전·후 종가의 비율로 별도 계산한다.
    split.index = pd.to_datetime(split.index, utc=True).as_unit("ns").asi8
    scales = (split.split / split.raw).round(5)

    def unit(t):
        return scales.loc[:t].iloc[-1]

    purchase = pd.read_csv(p / "first.csv").set_index("t")
    sale = pd.read_csv(p / "sell.csv").set_index("sold_at")
    assert purchase.index.is_unique and sale.index.is_unique
    for tab in [purchase, sale]:
        assert (tab.bid > 0).all() and (tab.ask >= tab.bid).all()
        assert (tab["at"] // MIN * MIN == tab.index).all()
    alerts = read("alert_ledger")
    quoted = alerts[alerts.scenario.isin(["notice_quote", "preview_quote"])]
    for r in quoted.itertuples():
        assert abs(purchase.at[r.entry, "ask"] * unit(r.entry) - r.entry_px) < 1e-8
        if r.exit < INF:
            assert abs(sale.at[r.exit, "bid"] * unit(r.exit) - r.exit_px) < 1e-8
    prints = pd.read_csv(p / "printed.csv")
    seen = pd.read_csv(p / "print_inputs.csv").set_index("path")
    labels = read("print_flags").set_index("id")
    for e in prints.itertuples():
        name = f"quotes/prints_{e.t}_{e.feed}.json"
        buf = (temp / name).read_bytes()
        assert hashlib.sha256(buf).hexdigest() == seen.at[name, "sha256"]
        raw = np.array(json.loads(buf))
        assert len(raw) == e.n == seen.at[name, "rows"]
        scale = unit(e.t)
        assert scale == e.factor and (unit(e.entry) != scale) == labels.at[e.id, "crossed_split"]
        # 원가격으로 목표가를 되돌려 주식 병합 전후를 점검한다.
        threshold = e.target / scale
        hits = raw[raw[:, 0] >= threshold - 1e-8]
        above = (raw[:, 0] > threshold + 1e-8).sum()
        volume = np.dot(hits[:, 0], hits[:, 1])
        assert len(hits) == e.at_or_above and above == e.above and abs(volume - e.dollars) < 0.001
        assert (volume >= 5000) == labels.at[e.id, "volume5000"]
        assert (above > 0) == labels.at[e.id, "strict"] and (len(hits) > 0) == labels.at[e.id, "reached"]
    print(
        dict(
            buy_minutes=len(purchase),
            sell_minutes=len(sale),
            target_events=len(prints),
            unique_minutes=len(seen),
            market_trades=int(seen.rows.sum()),
            alert_trades=len(quoted),
        )
    )


def check_peers(d):
    peers = read("r1_peers")
    assert not peers.duplicated(["raw_id", "peer_id"]).any()
    raw = read("raw_signals").set_index("id")
    by_id = peers.drop_duplicates("raw_id")
    accepted = read("confirmation_ledger").query("rule=='r1' and scenario=='lag1'")
    for var, flag in [("once", "all_peers"), ("kst_peers", "kst_peers")]:
        tab = accepted[accepted.decision == var].set_index("id").sort_index()
        traced = by_id[by_id[flag]].set_index("raw_id").sort_index()
        assert tab.index.equals(traced.index)
        assert (tab.entry.values == traced.entry.values).all()
        np.testing.assert_allclose(tab.ret, traced.ret)
    for i, group in peers.groupby("raw_id"):
        t = raw.at[i, "entry"]
        found = d[(d.rule != "r1") & (d.entry < t) & (d.exit > t)]
        assert set(found.id) == set(group.peer_id) and group.n_peers.eq(len(found)).all()
        assert group.peer_in_window.eq(group.peer_entry.map(permitted)).all()
    return len(by_id)


def check_chart():
    html = (RESULTS.parent / "soxs-fill-comparison.html").read_text(encoding="utf-8")
    matches = re.findall(r'data-viz-chart data-key="([^"]+)">\s*([\s\S]*?)</script>', html)
    stats = pd.concat([read("execution"), read("alert_execution")]).set_index(["window", "scenario", "rule"])
    assert len(matches) == 20 and len(dict(matches)) == 20
    names = {"쉬었다 간다": "b50", "R1": "r1", "오늘도 간다": "day", "속지마": "gap", "안죽었다": "low"}
    for key, payload in matches:
        win, alt = key.split("-")
        config = json.loads(payload)
        lo, hi = config["spec"]["xDomain"]
        assert len(config["rows"]) == 10 and set(v[0] for v in config["rows"]) == set(names)
        for j, (label, _, value, n, pending, dd) in enumerate(config["rows"]):
            row = stats.loc[win, alt if j % 2 else "lag1", names[label]]
            assert lo <= value <= hi and abs(row["cum"] - value) < 1e-8
            assert row["n"] == n and row["pending"] == pending and dd == f"{row['mdd']:.2%}"
    return len(matches)


def audit():
    temp = scratch()
    d, _, cal = inputs(temp)
    m, x = Tape("SOXS", temp, cal), Tape("SOXX", temp, cal)
    info = read("context").set_index("id")
    ids, data = independent(d, m)
    main = read("ledger").query("scenario=='lag1'").sort_values("id")
    assert main.id.tolist() == ids
    for t in main.itertuples():
        r, plan, start, exit_t, price, ret = data[t.id]
        assert (r, plan, start, exit_t) == (t.rule, t.plan, t.entry, t.exit)
        assert abs(price - t.entry_px) < 1e-8 and abs(ret - t.ret) < 1e-9
    training = check_training(data, info)
    events = check_events(d, info, x, m)
    export = check_export()
    decisions = read("gates")
    assert not decisions.both.any()
    for scope in ("q4", "roll"):
        subset = read("forward").query("window==@scope and scenario=='lag1' and rule!='split'")
        flags = (subset.alt_cum > subset.base_cum + 1e-9) & (subset.alt_mdd >= subset.base_mdd - 1e-9)
        if scope == "q4":
            flags &= subset.alt_n >= 5
        assert dict(zip(subset.rule, flags)) == dict(zip(decisions.rule, decisions[scope]))
    returns = read("daily")
    print(
        dict(
            raw_events=events,
            accepted=len(ids),
            candidates=len(data),
            training=training,
            scenarios_windows=export,
            days=len(returns),
            daily_series=check_daily(),
            paired_observations=check_pairs(),
            traced_r1=check_peers(d),
            rearm_windows=confirm_ledgers(m),
            charts=check_chart(),
            removed_blocks=check_phases(info, m, Tape("SOXL", temp, cal)),
        )
    )


class TestBoundaries(unittest.TestCase):
    def test_local_time_on_fall_back_weekend(self):
        from matched import same_minute

        for day, expected in (("2026-11-02", "11-01 22:15"), ("2026-10-26", "10-25 22:15")):
            self.assertEqual(same_minute(pd.Timestamp(day).date(), 22 * 60 + 15), stamp(expected))

    def test_timezone(self):
        for time, allow in (
            ("2026-11-05 07:59", False),
            ("2026-11-05 08:00", True),
            ("2026-11-05 23:59", True),
            ("2026-11-06 00:00", False),
        ):
            t = pd.Timestamp(time, tz=KST).value
            self.assertEqual(tradable(t), allow)
            self.assertEqual(tradable(t), permitted(t))

    def test_simultaneous_and_busy(self):
        t = stamp("11-16 09:30")
        pool = [
            Trade(idx, "b50", t + k * MIN, t + (k + 1) * MIN, t + (k + 5) * MIN, 100, 101, "target")
            for idx, k in enumerate([0, 2, 3, 8])
        ]
        info = pd.DataFrame(dict(all=[True] * 4, ties=[1, 0, 0, 0]))
        got, skipped = book(pool, info, joint=True)
        self.assertEqual([x.id for x in got], [1, 3])
        self.assertEqual(skipped, {0: "simultaneous", 2: "busy"})

    def test_stop_priority_and_wait(self):
        t = stamp("11-16 09:30")
        ts = t + np.arange(20) * MIN
        tape = SimpleNamespace(
            t=ts,
            h=np.full(20, 106.0),
            l=np.full(20, 92.0),
            o=np.full(20, 100.0),
            rth=np.ones(20, bool),
            auction=np.zeros(20, bool),
            closes=np.array([t + 30 * MIN, END + MIN]),
        )
        trade = SimpleNamespace(id=1, entry=t, rule="r1")
        result = resolve(trade, tape, 0, 100.0)
        self.assertEqual((result.why, result.exit, result.sold, result.tie), ("stop", t + 6 * MIN, 95.0, True))
        trade.rule = "b50"
        self.assertEqual(resolve(trade, tape, 0, 100.0).exit, t + 2 * MIN)

    def test_completed_calendar(self):
        import exchange_calendars as xc

        sched = xc.get_calendar("XNYS").schedule
        self.assertEqual(sched.loc["2026-11-27", "close"].value, stamp("11-27 13:00"))
        self.assertEqual(sched.loc["2026-10-30", "open"].tz_convert(KST).hour, 22)
        self.assertEqual(sched.loc["2026-11-02", "open"].tz_convert(KST).hour, 23)


if __name__ == "__main__":
    tests = unittest.defaultTestLoader.loadTestsFromTestCase(TestBoundaries)
    if not unittest.TextTestRunner().run(tests).wasSuccessful():
        raise SystemExit(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="study.py 실행 뒤 임시 원시 체결·호가까지 검증")
    args = parser.parse_args()
    audit()
    if args.raw:
        check_ticks(scratch())
