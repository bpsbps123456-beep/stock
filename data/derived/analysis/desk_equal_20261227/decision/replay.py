"""Check the two previously specified allocations against ranks known before the open."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SRC = OUT.parent
sys.path.insert(0, str(SRC))

from core38 import (  # noqa: E402
    H2, Q4, NOV, DEC, LIVE, END, PREV, TIMES, plan, stats, read, dd, ret, average,
)
from nested38 import Matched, verified  # noqa: E402
from fills38 import confirm_inventory  # noqa: E402
from stress37 import desk_prices, calc  # noqa: E402
from gbrc import manifest  # noqa: E402

LOCK = OUT / "inputs_manifest.json"
PAIR = ("drop1_25", "drop5_25")
METHODS = ("usual", "first", "retry", "better")
FLIP = "2026-12-17"


def verify_inputs():
    assert verified() == "b75d11808e10"
    if not LOCK.exists():
        paths = [
            SRC / f for f in (
                "inputs_manifest.json", "sensitivity_manifest.json", "calendar.csv",
                "adoption_daily.csv", "sensitivity.csv", "profiles.csv", "rank_forward.csv",
                "fills38.py", "nested38.py", "core38.py", "overfit.csv",
            )
        ]
        paths += [PREV / f for f in ("saved.csv", "account.csv", "desk_marks.csv", "ranks.csv")]
        paths += [OUT / "BRIEF.md"]
        manifest.write(LOCK, paths, provider="Gen 38 and archived pre-open order in Gen 32 saved.csv")
    print("Decision input", manifest.sha12(manifest.verify(LOCK)), flush=True)


def evidence(check_raw):
    # freeze.py appends each signed signal's five rows without reordering them.
    saved = {}
    with (PREV / "saved.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            saved.setdefault(r["day"], {})[r["ticker"]] = r
    paper = read("calendar")
    paper = paper[(paper["mode"] == "paper") & (paper.rule == PAIR[0])].set_index("day")
    assert len(saved) == 9 and list(saved) == list(paper.index)
    result = []
    for t, group in saved.items():
        prior = paper.at[t, "reference"].split()
        assert len(group) == 5 and set(group) == set(prior)
        if check_raw:
            from desk import config, daily_defense as daily, daily_settlement as settlement
            raw = daily.load(t)
            assert raw and not raw["late"] and raw["changed"] == paper.at[t, "changed"]
            assert pd.Timestamp(raw["observed_at"]) < config.market_calendar().session_open(t)
            assert [r["ticker"] for r in sorted(raw["names"], key=lambda a: a["rank"])] == list(group)
            assert (daily.folder() / "fills" / (t + ".json")).is_file()
            bars = settlement.settlement(raw)
            for r in raw["names"]:
                k = r["ticker"]
                assert all(float(group[k][f]) == r[f] for f in ("volatility", "weight"))
                assert float(group[k]["high"]) == bars[k]["high"]
        result.append(dict(day=t, changed=paper.at[t, "changed"], archived=" ".join(group),
                           reconstructed=" ".join(prior), differs=list(group) != prior))
    table = pd.DataFrame(result)
    assert list(table.loc[table.differs, "day"]) == [FLIP, "2026-12-23"]
    assert list(table.loc[table.changed & table.differs, "day"]) == [FLIP]
    assert table.changed.sum() == 6
    assert list(saved[FLIP])[:2] == ["JBL", "LYB"]
    return saved, table


class AsRecorded(Matched):
    """The original account, changing only the order of known members at rotation."""

    def __init__(self, saved):
        super().__init__()
        self.saved = saved

    def weights(self, t, r, names):
        normal = super().weights(t, r, names)
        if r.mod not in PAIR or t not in self.saved:
            return normal
        original = sorted(names, key=lambda k: (self.rows[t][k].rank, k))
        known = list(self.saved[t])
        if set(names) == set(known):
            ordered = known
        elif t == FLIP and original[:2] == known[1::-1]:
            # Both are in this alternative basket, and first/second in the full screen.
            ordered = known[:2] + original[2:]
        else:
            return normal
        skip = ordered[0 if r.mod == PAIR[0] else -1]
        if skip not in normal:
            return normal
        assert t == FLIP and r.mod == PAIR[0] and skip == "JBL" and "LYB" not in normal
        return {k: 0.25 for k in names if k != skip}


def paper_check(m, proof):
    desk_prices(m)
    old = read("adoption_daily", index=0)
    log = read("account", PREV, 0).nav_krw.pct_change().loc[LIVE:]
    base = m.single(m.experiment("base", LIVE, True), 0)
    marks = set(read("desk_marks", PREV)[["day", "ticker"]].itertuples(index=False, name=None))
    rows = []
    for k in ("base", *PAIR):
        p = m.experiment(k, LIVE, True)
        for method in METHODS:
            leg = calc(m, p, 0, method, proof, set(), LIVE)
            for day, names in leg.names.items():
                assert set(names.split()) == set(m.saved[day])
                assert all((day, name) in marks for name in names.split())
            x = (1 + log) * (1 + leg.usd) / (1 + base.usd) - 1
            before = old[method + "_" + k]
            same = (x.index < FLIP) if k == PAIR[0] else slice(None)
            np.testing.assert_allclose(x[same], before[same], atol=1e-11, rtol=0)
            rows.append(dict(rule=k, fill=method, archived=ret(x), dd=dd(x),
                             reconstructed=ret(before), exits=leg.exits.sum()))
            if method == "usual":
                old["archived_" + k] = x
    return pd.DataFrame(rows), old.filter(regex="^archived").reset_index()


def windows(m, proof):
    old = read("sensitivity")
    old = old[old.h == 0].set_index(["mode", "fill", "start", "rule"])
    profiles = read("profiles").set_index(["mode", "origin", "anchor", "period", "rule"])
    rows, rolling = [], []
    for mode in ("mid", "book", "open"):
        for k in ("base", *PAIR):
            for origin, anchor, period, begin in (
                ("fixed", H2, "H2", H2), ("fixed", H2, "Q4", Q4),
                ("keep", NOV, "NovPlus", NOV), ("keep", DEC, "Dec", DEC),
                ("reset", NOV, "NovPlus", NOV), ("reset", DEC, "Dec", DEC),
            ):
                p = plan(k, origin, anchor)
                q = stats(m.legs(p, mode), begin, END)
                prior = profiles.at[(mode, origin, anchor, period, k), "gain"]
                if k != PAIR[0]:
                    np.testing.assert_allclose(q["gain"], prior, atol=1e-11, rtol=0)
                rows.append(dict(mode=mode, origin=origin, from_day=begin, rule=k, previous=prior,
                                 **{f: q[f] for f in ("gain", "dd", "days", "fee10", "fee25")}))
            if k == "base":
                continue
            for t in [t for t in m.days if t >= NOV]:
                p = m.experiment(k, t)
                for method in (METHODS if mode == "book" else ["usual"]):
                    if mode == "book":
                        legs = [calc(m, p, j, method, proof, set(), t) for j in TIMES]
                    else:
                        legs = m.legs(p, mode)
                    path = average([leg.krw for leg in legs]).loc[t:]
                    prior = old.at[(mode, method, t, k), "gain"]
                    if t > FLIP or k == PAIR[1]:
                        np.testing.assert_allclose(ret(path), prior, atol=1e-11, rtol=0)
                    rolling.append(dict(mode=mode, fill=method, start=t, rule=k, previous=prior,
                                        gain=ret(path), dd=dd(path)))
    return pd.DataFrame(rows), pd.DataFrame(rolling)


def chart_returns(m, dates):
    """Feed the corrected first-place comparison to the existing offline view."""
    runs = {
        "novplus": ("keep", NOV), "dec": ("keep", DEC), "late": ("keep", LIVE),
        "dec_reset": ("reset", DEC), "dec_fixed": ("fixed", H2),
    }
    daily = read("calendar")
    old = daily[(daily.rule == PAIR[0]) & (daily.day >= FLIP)]
    rows = []
    for (mode, scope), g in old.groupby(["mode", "scope"]):
        if mode == "paper":
            path = dates.set_index("day")["archived_" + PAIR[0]]
        else:
            path = m.series(plan(PAIR[0], *runs[scope]), mode)
        for item in g.itertuples():
            rows.append(dict(mode=mode, scope=scope, day=item.day, rule=item.rule,
                             before=item.return_krw, corrected=path[item.day]))
    assert len(rows) == 11 * 6
    return pd.DataFrame(rows)


def check_desk(saved, dates):
    """Replay the production simulator offline. Never create or change a real allocation."""
    from dataclasses import replace
    from datetime import datetime
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch
    from desk import daily_allocation, daily_defense, daily_settlement, sim_account

    # Use exactly the recorded pre-open observations, not the regenerated SIP order.
    ref = {t: daily_defense.load(t) for t in saved}
    minute = {t: daily_settlement.settlement(row) for t, row in ref.items()}
    market = read("sessions", PREV, 0)
    marks = read("desk_marks", PREV)
    book = SimpleNamespace(days=market.index.tolist(), fx=market.fx.to_numpy())
    book.opn = marks.pivot(index="day", columns="ticker", values="open").reindex(market.index)
    book.cls = marks.pivot(index="day", columns="ticker", values="close").reindex(market.index)
    book.cls["SOXX"] = market.soxx
    assert market.loc[LIVE:].off.all()

    def settle(row):
        return {r["ticker"]: minute[row["session"]][r["ticker"]] for r in row["names"]}

    def simulate():
        sim = sim_account.simulate(book, SimpleNamespace(), start=LIVE, settle_daily=settle)
        assert not sim["pending_since"] and sim["as_of"] == END
        return pd.Series(sim["history"]["usd"]).pct_change().iloc[1:].to_numpy(), sim["events"]

    base, _ = simulate()
    rule = replace(daily_allocation.RULE, effective=LIVE)
    with (TemporaryDirectory() as scratch,
          patch.object(daily_allocation, "RULE", rule),
          patch.object(daily_defense, "folder", return_value=Path(scratch)),
          patch.object(daily_defense, "load", side_effect=ref.get)):
        for t, raw in ref.items():
            projected = daily_allocation.load(t, now=datetime.fromisoformat(raw["observed_at"]))
            if raw["changed"]:
                invested = list(saved[t])[:4]
            assert [r["ticker"] for r in projected["names"]] == invested
            assert all(r["weight"] == 0.25 for r in projected["names"])
        candidate, events = simulate()
    adjusted = (1 + dates.archived_base) * (1 + candidate) / (1 + base) - 1
    np.testing.assert_allclose(adjusted, dates.archived_drop5_25, rtol=0, atol=1e-11)
    assert sum(e.get("kind") == "profit" for e in events) == 7
    assert [e["count"] for e in events if "kind" not in e] == [4] * 6
    print("Desk parity: 45 observations, 6 four-name allocations, 7 exits, 9 daily returns verified")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-raw", action="store_true", help="require the nine original signed records and fills")
    args = parser.parse_args()
    verify_inputs()
    saved, changes = evidence(args.check_raw)
    proof = confirm_inventory()
    m = AsRecorded(saved)
    history, rolling = windows(m, proof)
    paper, dates = paper_check(AsRecorded(saved), proof)
    chart = chart_returns(m, dates)
    if args.check_raw:
        check_desk(saved, dates)
    assert len(rolling) == 38 * 6 * 2
    for name, frame in [("ranks", changes), ("paper", paper), ("dates", dates),
                        ("windows", history), ("starts", rolling), ("chart", chart)]:
        frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.13g", lineterminator="\n")
    print(paper.to_string(index=False))
    for (mode, method), g in rolling.groupby(["mode", "fill"]):
        for since in (NOV, DEC):
            both = g[g.start >= since].pivot(index="start", columns="rule", values="gain")
            diff = both[PAIR[1]] - both[PAIR[0]]
            print(mode, method, since, "drop5 wins", int((diff > 0).sum()), "/", len(diff),
                  "mean pp", round(100 * diff.mean(), 3))


if __name__ == "__main__":
    main()
