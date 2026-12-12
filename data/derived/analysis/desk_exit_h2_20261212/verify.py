"""Research-specific consistency tests. Run from the repository root with Python -B."""

from __future__ import annotations

import json
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from market import Market, HERE, MINUTES, Attack, CURRENT, manifest
from collect import ROOT, REF, BASE
from engine import run, stats, contrib
from exits import check, simulate, paths, Rule, Lot, rebalance, limit_price, stop_quote
from observations import attach, modes, LATER
from starts import enrich
from robustness import RULES, quote_paths
from remainder import rules
from inference import panel
from forward import score, validated, check_protocol
from gbrc import overfit


def close(a, b, atol=1e-9):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0)


def lock_check():
    # Verify both order and file fingerprints, including nested input collections.
    names = ["inputs", "daily", "observations", "limit", "bid", "study", "start", "hours"]
    for path in [HERE / (n + "_manifest.json") for n in names] + [
        HERE / "forward/inputs_manifest.json",
        HERE / "source_proof.json",
        BASE / "inputs_manifest.json",
        BASE / "intraday_manifest.json",
        BASE / "observations_manifest.json",
    ]:
        m = json.loads(path.read_text(encoding="utf8"))
        all_hash = hashlib.sha256(
            "\n".join(e["path"] + " " + e["sha256"] for e in m["files"]).encode()
        ).hexdigest()
        assert m["combined_sha256"] == all_hash
        for e in m["files"]:
            name = (ROOT / e["path"]).resolve()
            name.relative_to(ROOT)
            assert not Path(e["path"]).is_absolute()
            if path.name == "source_proof.json":
                # This lineage list documents extraction sources. The actual test
                # consumes the frozen materialized rows in daily_manifest instead.
                continue
            b = name.read_bytes()
            if name == REF / "returns.csv" and b"\r" not in b:
                b = b.replace(b"\n", b"\r\n")
            assert hashlib.sha256(b).hexdigest() == e["sha256"], e["path"]
    with tempfile.TemporaryDirectory(prefix="gbrc-check-") as d:
        dest = Path(d) / HERE.relative_to(ROOT)
        dest.mkdir(parents=True)
        (dest / "BRIEF.md").write_bytes(b"deliberately changed test fixture")
        try:
            manifest.verify(HERE / "daily_manifest.json", root=Path(d))
        except manifest.ManifestMismatch as exc:
            assert "BRIEF.md" in str(exc)
        else:
            raise AssertionError("Changed source must not be accepted")


def execution_tests():
    # Hand-calculated sequences. These are tests only, never inputs to the study.
    p = SimpleNamespace(
        t=4,
        days=list("abcd"),
        off=np.ones(4, bool),
        terminal={},
        july=1,
        fx_ret=np.zeros(4),
        first_trade=np.zeros((4, 1)),
        scale=np.ones((4, 1)),
        op=np.array([[100.0], [100.0], [110.0], [97.0]]),
        cl=np.array([[100.0], [105.0], [102.0], [88.0]]),
        intra={
            15: {
                "high": np.array([[100.0], [103.0], [111.0], [99.0]]),
                "px": np.array([[100.0], [100.0], [110.0], [97.0]]),
            }
        },
        records={(2, 0, 15): [[15, 108.0, 104.0], [23, 103.0, 101.0], [38, 99.0, None]]},
    )
    plan = {1: {0: 1.0}}
    x = simulate(p, plan, Rule("L", 3), detail=True)
    assert len(x.fills) == 1 and x.fills[0].date == 2
    close(np.prod(1 + x.usd), 1.03)
    p.intra[15]["high"][1, 0] = 103.01
    x = simulate(p, plan, Rule("L", 3, 0.5), detail=True)
    assert len(x.fills) == 1 and x.fills[0].date == 1
    close(np.prod(1 + x.usd), (0.88 + 1.03) / 2)
    x = simulate(p, {**plan, 2: {0: 1.0}}, Rule("L", 3, block=True), detail=True)
    close(np.prod(1 + x.usd), 1.03)
    assert 0 not in x.holdings[2]
    x = simulate(p, plan, Rule("C", 3), detail=True)
    assert x.fills[0].date == 2
    close(np.prod(1 + x.usd), 1.1)
    x = simulate(p, plan, Rule("T", 3, giveback=1), detail=True)
    assert x.fills[0].date == 3
    close(np.prod(1 + x.usd), 0.97)
    assert stop_quote(p, 2, 0, 15, 111.0) == ("active", 110.0)
    assert stop_quote(p, 2, 0, 15, 104.0) == ("next", 101.0)
    assert stop_quote(p, 2, 0, 15, 101.0) == ("carry", None)
    assert stop_quote(p, 2, 0, 15, 95.0) == ("none", None)
    close(limit_price(24.59, 2, 1.0), 25.09)
    close(limit_price(50.0, 3, 0.5), 103.0)
    book = {0: Lot(0.005, 90.0, 1, 100.0)}
    cash, *_ = rebalance(p, 1, book, 0.5, {0: 1.0}, {}, {}, {})
    close(cash, 0)
    close(book[0].basis, 95.0)
    close(book[0].qty, 0.01)
    cash, *_ = rebalance(p, 1, book, 0.0, {0: 0.5}, {}, {}, {})
    close(cash, 0.5)
    close(book[0].basis, 95.0)
    quotes = {1: {0: (99.0, 101.0)}}
    book = {}
    cash, *_ = rebalance(p, 1, book, 1.0, {0: 1.0}, {}, {}, {}, quotes=quotes)
    close(book[0].qty, 1 / 101.0)
    close(cash, 0)
    cash, *_ = rebalance(p, 1, book, cash, {}, {}, {}, {}, quotes=quotes)
    close(cash, 99 / 101.0)
    # Even a genuine crossing before the first tradable window cannot generate a sale.
    p.first_trade[1, 0] = 15
    p.intra[25] = {"high": np.full((4, 1), 100.0), "px": np.full((4, 1), 100.0)}
    y = simulate(p, plan, Rule("L", 3), detail=True)
    assert y.fills[0].date == 2


def independent_december(p):
    # Closed-form buy-and-hold, price-capped exits and post-quorum liquidation.
    control = p.fresh("old", p.dec)
    js = list(control[p.dec])
    op = p.op[p.dec, js]
    fx = p.fx[-1] / p.fx[p.dec - 1]
    assert len(js) == 7
    close(stats(run(p, control).krw[p.dec :])[0], (p.cl[-1, js] / op).mean() * fx - 1)
    for m in MINUTES:
        for percent in (1, 2, 3, 4, 5, 6, 8, 10):
            price = np.ceil(op * (100 + percent) - 1e-8) / 100
            hit = p.intra[m]["high"][p.dec :, js] >= price + 0.01 - 1e-9
            ever = hit.any(axis=0)
            if percent == 2:
                assert sum(ever) == 6 and ever[js.index(p.id["M"])]
            if percent == 3:
                assert sum(ever) == 5 and not ever[js.index(p.id["M"])]
            for fraction in (1.0, 0.5):
                z = simulate(p, control, Rule("L", percent, fraction), m, detail=True)
                proceeds = np.where(
                    ever, price * fraction + p.cl[-1, js] * (1 - fraction), p.cl[-1, js]
                )
                close(stats(z.krw[p.dec :])[0], (proceeds / op).mean() * fx - 1)
                assert len(z.fills) == int(ever.sum())
                for e in z.fills:
                    assert e.date - p.dec == hit[:, js.index(e.j)].argmax()
            n = hit.cumsum(axis=0).astype(bool).sum(axis=1)
            if n.max() >= 4:
                d = int(np.argmax(n >= 4))
                remain = p.op[p.dec + d + 1, js] if p.dec + d + 1 < p.t else p.cl[-1, js]
                value = (np.where(hit[: d + 1].any(axis=0), price, remain) / op).mean()
                z = simulate(p, control, Rule("L", percent, tail="m"), m)
                close(stats(z.krw[p.dec :])[0], value * fx - 1)
    lots = pd.read_csv(HERE / "reversal.csv")
    account = pd.read_csv(HERE / "reversal_account.csv")
    for (d, m, k), f in lots.groupby(["start", "delay", "level"]):
        row = account[(account.start == d) & (account.delay == m) & (account.level == k)].iloc[0]
        close(f.edge.sum(), row["limit"] - row.hold)
        close(f.protected.sum() + f.unreached.sum(), f.loss.sum())
        assert f.confirmed.sum() == row.confirmed and f.hit.sum() == row.hit
        if k <= 3:
            assert row.hit == row.confirmed


def timing(p):
    a = Attack(p)
    assert a.check()[0] == 504
    assert p.off[p.nov :].all() and p.off[p.july :].sum() == 62
    assert sum(~p.off[p.oct :]) == 8
    assert p.t - p.july == 115 and p.t - p.nov == 29
    for tag, orders in p.both.items():
        z = run(p, orders, detail=True)
        err = np.max(np.abs(z.krw - run(p, a.switched(tag, CURRENT, strict=False)).krw))
        assert err < 5e-6
        for name in [CURRENT, "KoAct.res60.nav", "Union.rev5.eq", "TIME.vol63.eq"]:
            updated = a.switched(tag, name)
            for i in range(p.nov, p.t):
                assert orders.get(i) == updated.get(i)
    # Perturbing the current session's prices cannot change any opening selection.
    i = p.days.get_loc("2026-11-23")
    saved = p.vol[i:].copy()
    p.vol[i:] *= np.arange(2, 2 + p.vol.shape[1])
    alt = Attack(p)
    p.vol[i:] = saved
    for name in a.names():
        earlier = {t: w for t, w in a.plan(name).items() if t <= i}
        later = {t: w for t, w in alt.plan(name).items() if t <= i}
        assert earlier == later
    for name, plan in modes(p).items():
        ref = simulate(p, plan, RULES["T3x1"], detail=True)
        for m in MINUTES:
            v = simulate(p, plan, RULES["L3"], m, detail=True)
            assert v.missing.sum() == 0
            for event in v.fills:
                j, t = event.j, event.date
                assert p.intra[m]["high"][t, j] >= event.raw_target + 0.01 - 1e-9
                assert event.price >= event.basis * 1.03 - 1e-9
            assert all(0 <= x <= 1 + 1e-8 for x in v.exposure if abs(x) > 1e-9)
        for lo in [p.july, p.oct, p.nov, p.dec]:
            close(sum(contrib(p, ref, lo, p.t).values()), stats(ref.krw[lo:])[0])
        # No intraday highs, whether known or unknown, may affect close-only signals.
        high = p.intra[15]["high"].copy()
        p.intra[15]["high"][:] = np.nan
        close(simulate(p, plan, RULES["T3x1"]).krw, ref.krw)
        p.intra[15]["high"][:] = high
    assert set(p.old[p.initial]) == set(a.plan(CURRENT)[p.initial])


def outputs(p):
    original = pd.read_csv(HERE / "grid.csv")
    assert len(original) == 338 and original.missing.sum() == 0
    attack = original[original.model == "attack"]
    assert len(attack) == 192 and attack.Q4_ret.max() < 0
    phase = pd.read_csv(HERE / "phase.csv")
    assert len(phase) == 960 and phase.missing.sum() == 0
    for name in ("stress", "challenge", "remainder", "fresh", "remainder_fresh"):
        assert pd.read_csv(HERE / (name + ".csv")).missing.sum() == 0
    matrix = panel()
    assert matrix.index.equals(p.days[p.july :])
    summary = json.loads((HERE / "remainder.json").read_text(encoding="utf8"))
    assert summary["n"] == 458 and summary[summary["pick"]] == overfit.report_line(
        matrix.values, matrix.columns.get_loc(summary["pick"]), 13
    )
    s = pd.read_csv(HERE / "stress.csv")
    g = pd.read_csv(HERE / "contributions.csv")
    keys = ["name", "rule", "method", "window"]
    sums = g.groupby(keys).contribution.sum()
    close(s.set_index(keys).loc[sums.index].ret.to_numpy(), sums.to_numpy(), 1e-8)
    w = pd.read_csv(HERE / "start_sweep.csv")
    assert len(w) == 1248 and w.start.nunique() == 13 and w.start.min() == "2026-11-20"
    for k in ["hold", "T3x1", "L3", "L5"]:
        plan = p.fresh("volume", p.july)
        quote = quote_paths(p, plan, RULES[k])
        m = s[
            (s.name == "daily") & (s.rule == k) & (s.method == "quote") & (s.window == "H2")
        ].iloc[0]
        close(
            [stats(x.krw[p.july :])[0] for x in quote],
            m[["r5", "r15", "r25"]].astype(float).to_numpy(),
        )
    # Extra intraday coverage for start sensitivities must not modify the core results.
    enrich(p)
    for tag, plan in modes(p).items():
        for r in rules():
            col = tag + "|" + r.label
            vals = paths(p, plan, r)
            nav = np.mean([np.cumprod(1 + x.krw[p.july :]) for x in vals], axis=0)
            close(nav, np.cumprod(1 + matrix[col].to_numpy()), 1e-8)


def ui(p):
    text = (HERE / "compare.html").read_text(encoding="utf8")
    assert "__PAYLOAD__" not in text
    raw = text.split('id="data">')[1].split("</script>")[0]
    data = json.loads(raw)
    assert data["inputs"] == p.final_digest and data["paper"] == check_protocol()
    assert data["clock"] == manifest.sha12(manifest.verify(HERE / "hours_manifest.json"))
    assert len(data["views"]) == 15 and len(data["back"]) == 315
    hours = pd.read_csv(HERE / "hours.csv")
    assert len(hours) == 696
    outcomes = pd.DataFrame(
        data["back"],
        columns=[
            "start",
            "name",
            "m",
            "level",
            "high",
            "ret",
            "day",
            "hit",
            "confirmed",
            "edge",
            "kst",
            "awake",
        ],
    )
    assert (outcomes.kst.notna() == outcomes.hit.astype(bool)).all()
    assert (outcomes.awake <= outcomes.hit).all()
    gaps = pd.read_csv(HERE / "time_contribution.csv")
    close(gaps.gap + gaps.before + gaps.after, gaps.total)
    for tag, day in [("Dec", "2026-12-01"), ("Dec8", "2026-12-08")]:
        block = gaps[gaps.start == day]
        close(block.total.sum() + block.fx.iloc[0], data["control"][day])
        selection = outcomes[outcomes.start == day]
        book = hours[(hours.name == "old") & (hours.method == "open") & (hours.tag == tag)]
        for target in (1, 2, 3, 5):
            subset = selection[selection.level == target]
            assert len(subset) == 21
            for mode, flag in (("close", "hit"), ("midnight", "awake")):
                record = book[(book.cutoff == mode) & (book.rule == "L" + str(target))].iloc[0]
                close(record.ret, data["control"][day] + (subset[flag] * subset.edge).sum() / 3)
                close(record.fills, subset[flag].sum() / 3)
    example = outcomes[
        (outcomes.start == "2026-12-08") & (outcomes.level == 3) & (outcomes.m == 15)
    ]
    assert set(example.kst.dropna()) == {"12/09 00:53", "12/10 03:33"}
    assert not example.awake.sum()
    for label, folder in data["views"].items():
        assert len(folder["series"]) == 30
        for rows in folder["series"].values():
            assert len(rows) in (1, 3)
            assert all(len(x) == 4 and len(x[0]) + folder["offset"] == 115 for x in rows)
    # Independent replay of packed chart data over all available dates, including FX.
    source = pd.read_csv(HERE / "fresh.csv")
    extra = pd.read_csv(HERE / "remainder_fresh.csv")
    ref = pd.concat([source, extra], ignore_index=True).drop_duplicates(
        ["tag", "name", "rule", "method"]
    )
    for z in ref.itertuples():
        name = z.tag + "|" + z.name
        if name not in data["views"]:
            continue
        dataset = data["views"][name]
        key = z.method + "|" + z.rule
        if key not in dataset["series"]:
            continue
        sims = dataset["series"][key]
        fx = np.array(data["fx"][dataset["offset"] :])
        r = [(1 + np.array(x[0]) / data["scale"]) * (1 + fx) - 1 for x in sims]
        close(np.mean([stats(x) for x in r], axis=0), [z.ret, z.dd], 2e-8)
    assert "http://" not in text and "https://" not in text


def paper_fixture(p):
    # Simulate the independent forward evaluator on the already known December tape.
    book = run(p, p.fresh("volume", p.dec), detail=True)
    hist, tapes = {}, {}
    for i in range(p.dec, p.t):
        day = p.days[i]
        hist[day] = {"symbols": [p.tickers[j] for j in book.holdings[i]]}
        held = set(book.holdings[i]) | set(book.holdings.get(i - 1, {})) | set(p.baskets["20s", 12])
        tape = {}
        for j in held:
            row = {"first": p.first_trade[i, j]}
            for m in (*MINUTES, *LATER.values()):
                row[str(m)] = [p.intra[m][k][i, j] for k in ("px", "high")]
            for m in MINUTES:
                row["q" + str(m)] = [*p.quotes[m][i][j], 0]
            tape[p.tickers[j]] = row
        tapes[day] = tape
    results = score(p, p.days[p.dec :], hist, tapes)
    ref = pd.concat([pd.read_csv(HERE / (name + ".csv")) for name in ("fresh", "remainder_fresh")])
    for z in results.itertuples():
        mode = "volume" if z.model == "daily" else "old"
        rec = ref[
            (ref.tag == "Dec")
            & (ref.name == mode)
            & (ref.method == z.method)
            & (ref.rule == z.rule)
        ].iloc[0]
        close([z.krw, z.dd], [rec.ret, rec.dd])
    validated()


def main():
    lock_check()
    print("input locks and mutation guard passed")
    execution_tests()
    p = attach(Market())
    check(p)
    independent_december(p)
    print("basis, quantity, quotes, split, threshold, timing, stop, FX and quorum checks passed")
    timing(p)
    print("signal dates, fund parity and unmodified switches passed")
    outputs(p)
    ui(p)
    paper_fixture(p)
    print("458 profiles, chart, attribution, publication starts and paper fixture passed")


if __name__ == "__main__":
    main()
