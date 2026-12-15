"""Compare two SOXL cutoffs on the same four SOXS panels, without changing the alerts."""

from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
L = HERE.parent
A = L.parent
sys.path[:0] = [str(L), str(A)]
import base as b  # noqa: E402
from overlay import Study, WINS  # noqa: E402
from soxs_lights_20261215.run import dates_info  # noqa: E402

# R1 and Astra have different modules named market.
with patch.dict(sys.modules), patch.object(sys, "path", sys.path.copy()):
    sys.modules.pop("market", None)
    from r1_entry_20261215 import inputs as r1

MIN = b.MIN
read = b.read
PERIODS = ("Q3", "Q4")


def save(name, df):
    (HERE / name).write_bytes(df.to_csv(index=False, float_format="%.13g", lineterminator="\n").encode())


def verify():
    # Parent input locks include the entire SOXL minute tape and the R1 five-minute prices.
    b.verify()
    b.manifest.verify(L / "bid_manifest.json")
    b.manifest.verify(r1.engine.LOCK, b.CACHE)
    lock = HERE / "inputs_manifest.json"
    sources = [HERE / f for f in ("BRIEF.md", "soxl_1215.csv", "bids916.csv", "collect.py")]
    sources += [L / f for f in ("inputs_manifest.json", "bid_manifest.json", "bids.csv",
                                "quote_trades.csv", "lights.csv", "opportunities.csv",
                                "results.csv", "base.py", "overlay.py", "run.py")]
    sources += [r1.LOCK, r1.engine.LOCK, r1.engine.HERE / "study.py", b.R1 / "flow/events.csv",
                b.PINE / "verify/soxl_open.pine.inc"]
    if not lock.exists():
        b.manifest.write(lock, sources, provider=(
            "Verified nested SOXL/SOXS Alpaca SIP/BOATS tapes, XNYS, R1 and Astra ledgers, "
            "additional SOXS 09:16 SIP bids, Yahoo Finance SOXL 1m/5m separate 2026-12-15 snapshot."
        ))
    # The four upstream JSON files use Windows line endings. Git may check out
    # these and the historical source files with different EOLs on another PC.
    with tempfile.TemporaryDirectory(prefix="soxs_clock_") as tmp, patch.object(
        b.manifest, "ROOT", Path(tmp)
    ):
        copies = []
        for source in sources:
            dest = Path(tmp) / source.relative_to(b.ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = source.read_bytes().replace(b"\r\n", b"\n")
            dest.write_bytes(data.replace(b"\n", b"\r\n") if source.suffix == ".json" else data)
            copies.append(dest)
        obj = b.manifest.verify(lock, Path(tmp))
        assert b.manifest.build(copies)["combined_sha256"] == obj["combined_sha256"]
    print("time comparison", b.manifest.sha12(obj), flush=True)


def light(day, pre):
    if pd.isna(pre):
        return "gray"
    if pre < 0:
        return "green"
    return "gray" if pd.isna(day) else ("red" if day < 0 else "yellow")


def calendar(soxl):
    """Independently get the last trade of each interval [end-5m, end) from minute bars."""
    def last(end):
        i = soxl.t.searchsorted(end) - 1
        return soxl.c[i] if i >= 0 and end - 5 * MIN <= soxl.t[i] < end else np.nan

    rows = []
    cal = pd.read_csv(b.AST / "xnys.csv", index_col=0).loc["2026-01-01":"2026-12-14"]
    for date, row in cal.iterrows():
        op = pd.Timestamp(row.open).value
        assert b.stamp(op) == date + " 09:30"
        start = op - (745 if date >= "2026-12-07" else 805) * MIN
        night, first = last(op - 330 * MIN), last(start)
        day = night / first - 1
        base = last(op - 325 * MIN)
        a, z = last(op - 15 * MIN), last(op - 5 * MIN)
        early, current = a / base - 1, z / base - 1
        e, c = light(day, early), light(day, current)
        period = ("H1" if date < "2026-07" else "Q3" if date < "2026-10" else
                  "Q4" if date <= "2026-12-11" else "case")
        rows.append(dict(date=date, period=period, opening=op, early_kst=b.kst(op - 15 * MIN),
                         current_kst=b.kst(op - 5 * MIN), day=day, base=base, px15=a, px25=z,
                         pre15=early, pre25=current, color15=e, color25=c, same=e == c,
                         same_red=(e == "red") == (c == "red")))
    days = pd.DataFrame(rows).set_index("date")
    current = b.lights()
    prior = read(L / "lights.csv")
    pd.testing.assert_frame_equal(current, prior, check_exact=False, rtol=1e-10, atol=1e-12)
    audit = days.loc[current.date]
    x = read(r1.TAPE)
    for wall, col in [(240, "base"), (550, "px15"), (560, "px25")]:
        raw = x[x.wall == wall].set_index("session").loc[current.date]
        np.testing.assert_array_equal(raw.t + 5 * MIN, audit.opening - (565 - wall) * MIN)
        np.testing.assert_allclose(raw.c, audit[col], atol=1e-9, rtol=0)
    np.testing.assert_allclose(audit.day, current.day, atol=1e-9, rtol=0)
    np.testing.assert_allclose(audit.pre25, current.pre, atol=1e-9, rtol=0)
    assert list(audit.color25) == list(current.color)
    early = current.copy()
    early.check -= 10 * MIN
    early["check_kst"] = early.check.map(b.kst)
    early["pre"] = audit.pre15.to_numpy()
    early["color"] = audit.color15.to_numpy()
    early["alternate"] = [light(d, p) for d, p in zip(early["first"], early.pre)]
    extra = read(HERE / "soxl_1215.csv").pivot(index="end_et", columns="minutes", values="close")
    np.testing.assert_allclose(extra[1], extra[5], atol=1e-6)
    assert [s[11:16] for s in extra.index] == ["04:05", "09:15", "09:25"]
    print("12/15 supplemental", (extra[5] / extra[5].iloc[0] - 1).to_list())
    print(days.groupby("period")[["same", "same_red"]].agg(["sum", "size"]))
    print(days[~days.same][["day", "pre15", "pre25", "color15", "color25"]])
    save("days.csv", days.reset_index())
    return days, early, current


def prior_trades():
    normal = read(b.LEDGER).rename(columns={"entry_px": "paid", "exit_px": "sold"})
    astra = read(b.AD / "stress_ledger.csv")
    selected = dict(astra=astra[astra.book == "base_lag1"])
    for rule in ("gap", "day"):
        selected[rule] = normal[(normal.scenario == "lag1") & (normal.rule == rule)]
    assert [len(g) for g in selected.values()] == [158, 45, 59]
    return {rule: [b.Trade(i, rule, r.plan, r.entry, r.exit, r.paid, r.sold, r.reason)
                   for i, r in enumerate(g.itertuples())] for rule, g in selected.items()}


def r1_points(reg):
    engine = r1.engine
    tape = engine.load()
    rows = []
    for window in PERIODS:
        lo, hi = WINS[window]
        _, ledger, _ = engine.run(tape, lo, hi, engine.BASE)
        for r in reg[(reg.opening >= lo) & (reg.opening < hi)].itertuples():
            held = ledger[(ledger.entry < r.check) & (r.check < ledger.exit)]
            if held.empty:
                continue
            assert len(held) == 1
            x = held.iloc[0]
            # R1 records a stop or target with the END time of the affected five-minute bar.
            morning = r.opening < x.exit <= r.opening + 30 * MIN
            rows.append(dict(rule="r1", kind="held", window=window, date=r.date,
                             plan_kst=b.kst(x.signal), entry_kst=b.kst(x.entry),
                             end_kst=b.kst(x.exit), reason=x.reason, color=r.color,
                             check_kst=b.kst(r.check), stop30=morning and x.reason == "SL",
                             target30=morning and x.reason == "TP"))
    return pd.DataFrame(rows)


def events(m, reg, books, *, reproduce):
    study = Study(m, reg)
    rows, outcomes = [], []
    for name, xs in books.items():
        for period in PERIODS:
            lo, hi = WINS[period]
            rows.extend(dates_info(study, xs, name, lo, hi, period))
            if name == "gap":
                for policy in ("base", "red"):
                    res = study.run(xs, lo, hi, policy).metrics
                    outcomes.append(dict(window=period, policy=policy, cum=res["cum"], mdd=res["mdd"]))
    points = pd.DataFrame(rows)
    r = r1_points(reg)
    results = pd.DataFrame(outcomes)
    if reproduce:
        z = read(L / "opportunities.csv")
        cols = ["window", "date", "plan_kst", "entry_kst", "kind", "color", "check_kst",
                "action_kst", "price", "end_kst", "end_price", "reason", "remaining", "stop30", "target30"]
        for name in books:
            pd.testing.assert_frame_equal(points[points.rule == name][cols].reset_index(drop=True),
                                          z[z.rule == name][cols].reset_index(drop=True),
                                          check_exact=False, atol=1e-9, rtol=0)
        other = read(b.R1 / "flow/events.csv").query("period != 'case'")
        assert list(zip(r.date, r.entry_kst, r.end_kst, r.stop30, r.target30)) == list(
            zip(other.session, other.entry, other.exit, other.open_stop, other.open_target))
        out = read(L / "results.csv").query("test=='main' and rule=='gap'")
        for x in results.itertuples():
            prior = out[(out.window == x.window) & (out.policy == x.policy)].iloc[0]
            np.testing.assert_allclose([x.cum, x.mdd], [prior["cum"], prior.mdd], rtol=0, atol=1e-9)
    ev = pd.concat([r, points], ignore_index=True)
    ev["problem"] = np.where(ev.rule.isin(["gap", "day"]), ev.remaining < -1e-10, ev.stop30)
    ev["panel"] = ev.rule + "_" + ev.kind
    assert not ev.duplicated(["rule", "date", "plan_kst"]).any() and (ev.reason != "mark").all()
    return ev, results


def tally(ev, mode):
    z = ev.copy()
    z["red"] = z.color == "red"
    z["warned"] = z.red & z.problem
    z["missed"] = ~z.red & z.problem
    z["other"] = z.red & ~z.problem
    return z.groupby(["window", "panel"]).agg(n=("red", "size"), problems=("problem", "sum"),
             red=("red", "sum"), warned=("warned", "sum"), missed=("missed", "sum"),
             other=("other", "sum")).reset_index().assign(mode=mode)


def predict(ev, mode):
    """Use the same event for both clocks. Do not condition the clock on later outcomes."""
    z = ev.copy()
    z["settled"] = pd.to_datetime(z.end_kst).dt.tz_localize("Asia/Seoul").dt.tz_convert(b.ET)
    rows = []
    for x in z[z.window == "Q4"].itertuples():
        for method in ("fixed", "rolling"):
            cut = pd.Timestamp("2026-10-01" if method == "fixed" else x.date[:7] + "-01", tz=b.ET)
            start = (cut - pd.DateOffset(months=3 if method == "fixed" else 2)).strftime("%Y-%m-%d")
            past = z[(z.panel == x.panel) & (z.date >= start) & (z.settled < cut)]
            assert not past.empty and (past.date < x.date).all()
            same = past[past.color == x.color]
            train = past if x.color == "gray" or same.empty else same
            prob = (int(train.problem.sum()) + 1) / (len(train) + 2)
            rows.append(dict(panel=x.panel, date=x.date, plan_kst=x.plan_kst, mode=mode,
                             method=method, color=x.color, start=start, cutoff=cut.strftime("%Y-%m-%d"),
                             n=len(train), hits=int(train.problem.sum()), p=prob, outcome=x.problem,
                             brier=(prob - int(x.problem)) ** 2))
    return pd.DataFrame(rows)


def exposure(fixed, late, early):
    modes = {"current25": late, "color15": fixed, "both15": early}
    tab = pd.concat([tally(g, k) for k, g in modes.items()], ignore_index=True)
    print(tab.to_string(index=False))
    save("counts.csv", tab)
    keys = ["rule", "date", "plan_kst", "entry_kst", "window", "end_kst", "reason"]
    view = keys + ["kind", "color", "problem", "stop30", "target30", "remaining", "price", "end_price"]
    cmp = early[view].merge(late[view], on=keys, suffixes=("_15", "_25"), how="outer", validate="1:1")
    cmp = cmp.sort_values(["date", "plan_kst", "rule"])
    cmp["early_color_for_same_trade"] = cmp.date.map(fixed.groupby("date").color.first()).where(cmp.kind_25.notna())
    print(cmp.loc[(cmp.kind_15 != cmp.kind_25) | (cmp.color_15 != cmp.color_25),
                  ["rule", "date", "entry_kst", "kind_15", "kind_25", "color_15", "color_25", "stop30_25"]])
    save("events.csv", cmp)
    pre = pd.concat([predict(g, k) for k, g in modes.items() if k != "both15"], ignore_index=True)
    scores = pre.groupby(["panel", "method", "mode"]).brier.mean().unstack()
    print(scores.round(6))
    save("scores.csv", scores.reset_index())
    save("predictions.csv", pre)


def gap_results(early, late, res15, res25):
    ab = read(HERE / "bids916.csv").set_index("t")
    other = read(L / "bids.csv").set_index("t")
    old = read(L / "quote_trades.csv").query("rule=='gap'").set_index("date")
    e = early[early.rule == "gap"].set_index("date")
    c = late[late.rule == "gap"].set_index("date")
    assert e.index.equals(c.index) and (e.color.eq("red") == c.color.eq("red")).all()
    assert (e.end_price == c.end_price).all()
    rows = []
    for date, x in e.iterrows():
        t = pd.Timestamp(x.action_kst, tz="Asia/Seoul").value
        y = c.loc[date]
        assert b.stamp(t).endswith("09:16") and b.kst(t + 10 * MIN) == y.action_kst
        assert b.kst(t + 29 * MIN) == x.end_kst
        a, z, end = ab.loc[t], other.loc[t + 10 * MIN], other.loc[t + 29 * MIN]
        assert all(0 <= q["at"] - q.name < MIN for q in (a, z, end))
        p, q, f = [u.bid * u.factor for u in (a, z, end)]
        np.testing.assert_allclose([q, f], old.loc[date, ["alternative", "sell"]].astype(float))
        red = x.color == "red"
        rows.append(dict(date=date, window=x.window, red=red, open16=x.price, open26=y.price,
                         exit=x.end_price, remaining16=x.remaining, remaining26=y.remaining,
                         bid16=p, bid26=q, bid45=f, quote16=(p if red else f) / old.at[date, "buy"] - 1,
                         quote26=(q if red else f) / old.at[date, "buy"] - 1))
    deals = pd.DataFrame(rows)
    save("gap.csv", deals)
    print(deals[deals.red].round(5).to_string(index=False))
    summary = []
    for clock, table in [(16, res15), (26, res25)]:
        for x in table[table.policy == "red"].itertuples():
            g = deals[deals.window == x.window]
            red = g[g.red]
            summary.append(dict(window=x.window, minute=clock, n=len(red),
                losses=(red[f"remaining{clock}"] < -1e-10).sum(), quote_losses=(red.bid45 < red[f"bid{clock}"]).sum(),
                cum=x.cum, mdd=x.mdd, quote_cum=(1 + g[f"quote{clock}"]).prod() - 1))
    print(pd.DataFrame(summary).round(6))
    save("gap_returns.csv", pd.DataFrame(summary))


def main():
    verify()
    m, soxl, _ = b.tapes()
    days, a, z = calendar(soxl)
    books = prior_trades()
    late, res25 = events(m, z, books, reproduce=True)
    early, res15 = events(m, a, books, reproduce=False)
    fixed = late.copy()
    fixed["color"] = late.date.map(days.color15)
    exposure(fixed, late, early)
    gap_results(early, late, res15, res25)


if __name__ == "__main__":
    main()
