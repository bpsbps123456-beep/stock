"""재현 명령은 py -B study.py. --bars-only는 호가 요청 전의 분봉 검산 전용이다."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from sources import RESULTS, RULES, WINDOWS, Tape, scratch, inputs, kst
from replay import raw, candidates, book, features, FILTERS, SCENARIOS
from account import Clock, interval, numbers, verify_ledger, selections, follow
from outputs import write, desc, make_daily, fit_diagnostic


def groups(main, info, m):
    out = []
    for win in ("h2", "q3", "q4", "nov", "recent", "roll"):
        a, b = WINDOWS[win]
        for r in RULES:
            trades = interval(main[r], a, b)
            opp = "r1" if r == "b50" else "b50"
            tags = dict(
                alone=lambda row: row.n_other == 0,
                agree=lambda row: row.n_other > 0,
                one=lambda row: row.n_other == 1,
                two_plus=lambda row: row.n_other >= 2,
                red=lambda row: row.red > 0,
                none_red=lambda row: row.red == 0,
                up=lambda row: row.hot,
                not_up=lambda row: not row.hot,
                stale=lambda row: not np.isfinite(row.ret60),
            )
            if r in ("r1", "b50"):
                tags["with_" + opp] = lambda row: opp in row.other.split("|")
                tags["without_" + opp] = lambda row: opp not in row.other.split("|")
            for tag, func in tags.items():
                sub = [t for t in trades if func(info.loc[t.id])]
                out.append(dict(window=win, rule=r, group=tag, **numbers(sub, m, a, b)))
    return out


def simulate(d, m, info, clock, sched, pools, dest):
    reasons, ledger, tests, stage, run_results = [], [], [], [], []
    portfolios, daily, extras = [], {}, []
    for label, (pool, excluded) in pools.items():
        if label == "lag1":
            main = {}
        money = {}
        for r in RULES:
            unfiltered, busy = book(pool, info, r)
            money[r] = unfiltered
            rejects = {i: why for i, why in excluded.items() if info.at[i, "rule"] == r}
            rejects.update(busy)
            assert len(unfiltered) + len(rejects) == (d.rule == r).sum()
            for i, why in rejects.items():
                reasons.append(dict(scenario=label, rule=r, id=i, plan_kst=kst(info.at[i, "plan"]), reason=why))
            ledger.extend(desc(x, m, label) for x in unfiltered)
            if label == "lag1":
                main[r] = unfiltered
            for win, (a, b) in WINDOWS.items():
                tr = interval(unfiltered, a, b)
                tests.append(dict(scenario=label, rule=r, window=win, **numbers(tr, m, a, b)))
        single = book(pool, info, joint=True)[0]
        portfolios_by_kind = {"split": list(money.values()), "one": [single]}
        for mode, sleeves in portfolios_by_kind.items():
            p = clock.portfolio(sleeves)
            for win, (a, b) in WINDOWS.items():
                portfolios.append(
                    dict(
                        scenario=label,
                        mode=mode,
                        window=win,
                        n=sum(len(interval(s, a, b)) for s in sleeves),
                        **clock.stats(p, a, b),
                    )
                )
        for r, tr in money.items():
            p = clock.curve(tr)
            if label in SCENARIOS and label != "lag1":
                extras.append((r + "_" + label, p[0]))
            for win, (a, b) in WINDOWS.items():
                u = clock.stats(p, a, b)
                portfolios.append(dict(scenario=label, mode=r, window=win, n=len(interval(tr, a, b)), **u))
                if win == "h2":
                    v = numbers(tr, m, a, b)
                    for k in ("cum", "mdd"):
                        assert abs(u[k] - v[k]) < 1e-9
    write(dest, "execution", tests)
    write(dest, "carry", portfolios)
    write(dest, "rejected", reasons)
    write(dest, "ledger", ledger)
    write(dest, "groups", groups(main, info, m))
    pool = pools["lag1"][0]
    grids = []
    for r in RULES:
        for filt in FILTERS:
            q = book(pool, info, r, lambda _: filt)[0]
            daily[r + "_" + filt] = clock.curve(q)[0]
            for win, (a, b) in WINDOWS.items():
                grids.append(dict(rule=r, screen=filt, window=win, **numbers(interval(q, a, b), m, a, b)))
    write(dest, "screens", grids)
    small = make_daily(clock, sched, daily)
    measures = {"screens": fit_diagnostic(small)}
    wide = make_daily(clock, sched, dict(daily, **dict(extras)))
    measures["including_stresses"] = fit_diagnostic(wide)
    write(dest, "daily", wide)
    (dest / "bias.json").write_text(json.dumps(measures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(measures)
    checks, detail = [], []
    for win in ("q4", "roll"):
        a, b = WINDOWS[win]
        plans, logs = selections(pool, info, m, win)
        stage.extend(logs)
        for label, (actual, _) in pools.items():
            if label == "chart":
                continue
            base, chosen = {}, {}
            for r in RULES:
                base[r] = book(actual, info, r, start=a)[0]
                chosen[r] = follow(actual, info, r, plans[r])
                ref = numbers(base[r], m, a, b)
                alt = numbers(chosen[r], m, a, b)
                delta = clock.paired(clock.curve(chosen[r])[0], clock.curve(base[r])[0], a, b)
                assert abs(delta["delta"] - alt["cum"] + ref["cum"]) < 1e-9
                gate = (
                    alt["cum"] > ref["cum"] + 1e-10
                    and alt["mdd"] >= ref["mdd"] - 1e-10
                    and (win != "q4" or alt["n"] >= 5)
                )
                if label == "lag1":
                    checks.append(dict(rule=r, window=win, better=gate))
                    detail.extend(dict(window=win, **desc(x, m, "selected")) for x in chosen[r])
                run_results.append(
                    dict(
                        scenario=label,
                        rule=r,
                        window=win,
                        picks="/".join(p[2] for p in plans[r]),
                        gate=gate,
                        **{"base_" + k: v for k, v in ref.items()},
                        **{"alt_" + k: v for k, v in alt.items()},
                        **delta,
                    )
                )
            ref, alt = [clock.portfolio(list(bag.values())) for bag in (base, chosen)]
            delta = clock.paired(alt[0], ref[0], a, b)
            run_results.append(
                dict(
                    scenario=label,
                    rule="split",
                    window=win,
                    picks="individual",
                    **{"base_" + k: v for k, v in clock.stats(ref, a, b).items()},
                    **{"alt_" + k: v for k, v in clock.stats(alt, a, b).items()},
                    **delta,
                )
            )
    write(dest, "train", stage)
    write(dest, "forward", run_results)
    write(dest, "chosen_ledger", detail)
    gates = pd.DataFrame(checks).pivot(index="rule", columns="window", values="better")
    gates["both"] = gates.q4 & gates.roll
    write(dest, "gates", gates.reset_index())
    print(gates)
    return pd.DataFrame(ledger)


def quote_checks(q, pools, dest):
    audit = []
    for lag in (0, 1, 5):
        records = pools[f"lag{lag}"][0]
        for win in ("h2", "q4", "recent"):
            for r in (*RULES, "total"):
                ix = [x.entry for x in interval(records, *WINDOWS[win]) if x.rule == r or r == "total"]
                z = q.loc[ix]
                audit.append(
                    dict(
                        rule=r,
                        window=win,
                        lag=lag,
                        n=len(z),
                        valid=int(z.price.notna().sum()),
                        mean_bp=z.bp.mean(),
                        median_bp=z.bp.median(),
                        p90_bp=z.bp.quantile(0.9),
                        spread_median_bp=z.spread_bp.median(),
                        seconds_med=z.seconds.median(),
                        seconds_p90=z.seconds.quantile(0.9),
                    )
                )
    write(dest, "quotes", audit)


def evaluate(temp, dest, bars_only):
    d, ref, cal = inputs(temp)
    m, x = Tape("SOXS", temp, cal), Tape("SOXX", temp, cal)
    info, clk = features(d, m, x), Clock(m)
    original = raw(d)
    print("이전 원장 비교", verify_ledger(original, m, ref, WINDOWS))
    pools = {"chart": (original, {})}
    for name, opts in SCENARIOS.items():
        pools[name] = candidates(d, m, **opts)
    dest.mkdir(parents=True, exist_ok=True)
    if not bars_only:
        from quotes import collect

        q = collect(temp, d, m)
        for lag in (0, 1, 5):
            pools[f"ask{lag}"] = candidates(d, m, delay=lag, quotes=q)
        quote_checks(q, pools, dest)
    write(dest, "context", info)
    simulate(d, m, info, clk, cal, pools, dest)
    if not bars_only:
        from robust import audit
        from prints import check

        audit(d, info, m, x, clk, cal, pools, dest)
        check(temp, d, m, info, q, dest)
        from alerts import run

        notice = run(temp, d, m, info, q, clk, cal, dest)
        from concentration import run as decompose

        decompose(temp, cal, m, clk, info, pools, notice, dest)
        from outliers import inspect

        inspect(temp, dest)
        from rearm import evaluate as check_rearm, recover

        recover(temp)
        check_rearm(temp, d, m, x, clk, cal, info, dest)
        from challenge import run as challenge

        challenge(temp, d, m, x, clk, cal, dest)


def main(bars_only=False):
    temp = scratch()
    temp.mkdir(parents=True, exist_ok=True)
    if bars_only:
        return evaluate(temp, temp / "bars", True)
    # 모든 단계의 원자료 해시가 통과하고 나서만 공유 산출물을 갱신한다.
    with tempfile.TemporaryDirectory(dir=temp) as tmp:
        stage = Path(tmp)
        evaluate(temp, stage, False)
        files = sorted(stage.iterdir())
        assert files and all(p.suffix in (".json", ".csv") and p.stat().st_size < 10_000_000 for p in files)
        RESULTS.mkdir(parents=True, exist_ok=True)
        for p in files:
            target = RESULTS / p.name
            blob = p.read_bytes().replace(b"\r\n", b"\n")
            if not target.exists() or target.read_bytes().replace(b"\r\n", b"\n") != blob:
                target.write_bytes(blob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bars-only", action="store_true")
    main(parser.parse_args().bars_only)
