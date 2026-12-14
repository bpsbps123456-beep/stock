"""Re-use the v3 Pine study's frozen 103 visible entries. Never train on Monday."""

from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd

from market import (
    A,
    HERE,
    ROOT,
    LOCK,
    PRIOR,
    MIN,
    OCT,
    WIN,
    Trade,
    prior,
    interval,
    numbers,
    tradable,
    save,
    read,
    write_json,
    lock_inputs,
)
from pinned import PROOF, verify_v3
from rules import Engine, Spec, join, rows
from stress import single
from adapting import replay, LENS
from account import Clock
from grid import grid, TEMP, trial_sets, diagnosis

# exits imports its own backtest and audit modules. Run this study in a separate process.
EXITS = A / "soxs_b50_exits_20261214"
B50 = A / "soxs_b50_july_20261214"
sys.path.insert(0, str(EXITS))
from exits import Position, RULE, ready

VERSION = RULE["T8a180"]
INPUTS = [
    LOCK,
    HERE / "CURRENT.md",
    HERE / "learn_manifest.json",
    HERE / "learn_daily.csv",
    HERE / "adapt_selection.csv",
    B50 / "inputs_manifest.json",
    B50 / "results/ledger.csv",
    B50 / "results/stress.csv",
    A / "raw_rescan_20261211/pine/soxs_rest_and_go_v3.pine",
    EXITS / "exits.py",
    A / "soxs_b50_stop_20261214/backtest.py",
]
STOPS = (0.75, 1.25, 1.5, 3)


def visible(m):
    df = pd.read_csv(B50 / "results/ledger.csv", float_precision="round_trip")
    df = df[(df.window == "h2") & (df.code == VERSION.name)]
    assert len(df) == 103 and (df.start_kst == df.signal_kst).all()
    out = []
    for r in df.itertuples():
        t = pd.Timestamp(r.signal_kst, tz="Asia/Seoul").value
        sig = SimpleNamespace(id=r.id, signal=t)
        i = m.first_open(t)
        assert i >= 0 and t == m.t[i] and abs(r.paid - m.o[i]) < 1e-9
        # Verify that every observation was still available when the expected chart shows it.
        x = Position(m, None, sig, i, "main").resolve(VERSION)
        assert not out or ready(out[-1][1]) <= t
        assert x.exit == pd.Timestamp(r.end_kst, tz="Asia/Seoul").value
        assert (x.why, x.level) == (r.reason, r.step) and abs(x.sold - r.sold) < 1e-9
        out.append((sig, x))
    return out


def delayed(m, chart, case):
    out = []
    for sig, z in chart:
        if out and sig.signal < ready(out[-1]):
            continue
        i = m.first_open(sig.signal + (5 if case == "lag5" else 1) * MIN)
        if i < 0 or not tradable(m.t[i]) or m.t[i] >= z.exit:
            continue
        # At the delayed fill we only ask whether the chart has already closed.
        pos = Position(m, None, sig, i, "entry_turn1")
        if case == "regular":
            pos.live = m.rth[pos.sl]
            pos.tp &= pos.live
        x = pos.resolve(VERSION)
        out.append(Trade(x.id, "v3", x.plan, x.entry, x.exit, x.paid, x.sold, x.why, x.tie))
    return out


def validate(m, xs):
    prior_results = pd.read_csv(B50 / "results/stress.csv").query(
        "mode == 'entry_turn1' and code == 'T8a180'"
    )
    assert set(prior_results.window) == {"h2", "q4"}
    for r in prior_results.itertuples():
        a, b = WIN[r.window.upper()]
        res = numbers(interval(xs, a, b), m, a, b)
        for k in ("n", "pending", "cum", "mdd", "worst", "cost10", "cost25"):
            assert abs(res[k] - getattr(r, k)) < 1e-9, (r.window, k, res[k], getattr(r, k))


def books(e, chart, case):
    v = delayed(e.m, chart, case)
    if case == "lag1":
        validate(e.m, v)
    raw = {f"a{sl:g}": single(e, Spec(sl=sl), case) for sl in STOPS}
    day = read("adapt_selection.csv").query("menu == 'small'")
    buy = {"base": join(raw["a1.5"]), "sl125": join(raw["a1.25"]), "wide": join(raw["a3"])}
    for look in LENS:
        k = "d" + str(look)
        buy[k] = replay(day[day["mode"] == k], raw)
    return v, buy


def summarize(e, clock, v, paths, case, reverse, data, ledger, full):
    # Only funded signals compete. An earlier trade that is still open blocks a later decision.
    tag = "astra_first" if reverse else case
    family = {"v3": (v, v, [])}
    for k, ax in paths.items():
        peer = [x for x in v if x.plan >= OCT] if k.startswith("d") else v
        mixed = join(ax, peer) if reverse else join(peer, ax)
        family[k] = (mixed, peer, ax)
    for key, (xs, peer, astr) in family.items():
        ledger.extend(rows(e.m, xs, tag + "_" + key))
        if tag == "lag1" and not key.startswith("d"):
            full[key] = e.daily(xs)
        for win in ("H2", "Q3", "Q4", "Nov+", "M12"):
            a, b = WIN[win]
            if a < OCT and (tag != "lag1" or key.startswith("d")):
                continue
            chosen = interval(xs, a, b)
            s = numbers(chosen, e.m, a, b)
            nv = sum(x.rule == "v3" for x in chosen)
            na = len(chosen) - nv
            missing = len(interval(peer, a, b)) - nv
            missing_a = len(interval(astr, a, b)) - na
            assert missing >= 0 and missing_a >= 0
            data.append(
                dict(
                    case=tag,
                    rule=key,
                    window=win,
                    v3=nv,
                    astra=na,
                    v3_missed=missing,
                    astra_missed=missing_a,
                    **s,
                )
            )
    for win in ("Q4", "Nov+", "M12"):
        a, b = WIN[win]
        mixed = [interval(family["d" + str(n)][0], a, b) for n in LENS]
        results = [numbers(xs, e.m, a, b) for xs in mixed]
        path = clock.portfolio(mixed)
        scores = clock.stats(path, a, b)
        assert np.isclose(scores["cum"], np.mean([r["cum"] for r in results]))
        for col in ("cost10", "cost25"):
            scores[col] = np.mean([r[col] for r in results])
        data.append(dict(case=tag, rule="daily", window=win, **scores))


def bias(full):
    path = TEMP / "grid.npy"
    if not path.is_file():
        grid(Engine(prior.tape("SOXS")), trial_sets())
    core = np.load(path)
    np.testing.assert_allclose(np.prod(1 + core, axis=0) - 1, read("grid.csv").full_cum, atol=1e-10)
    earlier = pd.read_csv(PRIOR / "minute_daily.csv").iloc[:, 1:].to_numpy()
    added = pd.DataFrame(full)
    assert added.shape == (115, 4)
    total = np.column_stack([core, read("additional_daily.csv"), read("learn_daily.csv"), added])
    assert total.shape == (115, 6328)
    result = [
        diagnosis(total, 18, "12_to_18"),
        diagnosis(np.column_stack([earlier, total]), 18, "11_to_18"),
    ]
    save(added, "current_daily.csv")
    write_json(result, "bias_current.json")


def run():
    lock_inputs()
    proof = verify_v3()
    assert set(INPUTS) == {ROOT / f["path"] for f in proof["files"]}
    print(PROOF.name, proof["combined_sha256"][:12])
    m = prior.tape("SOXS")
    chart = visible(m)
    e, clock = Engine(m), Clock(m)
    data, ledger, full = [], [], {}
    for case in ("lag1", "lag5", "regular"):
        v, paths = books(e, chart, case)
        summarize(e, clock, v, paths, case, False, data, ledger, full)
        if case == "lag1":
            summarize(e, clock, v, paths, case, True, data, ledger, full)
    bias(full)
    table = pd.DataFrame(data)
    save(table, "current.csv")
    save(ledger, "current_ledger.csv")
    print(
        table.query(
            "rule in ('v3','base','sl125','wide','daily') and (case=='lag1' or window=='Q4')"
        )["case rule window v3 astra v3_missed astra_missed cum mdd cost25".split()]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
