"""장외 주문 종류 분해 및 사후 관찰 후보 반박. 모든 대안은 앞선 선발과 분리한다."""

import json

import pandas as pd

from sources import RULES, WINDOWS
from account import interval, numbers
from replay import book, ACCESS, candidates


def quantify(q, m, clock, a, b):
    current = interval(q, a, b)
    va = clock.curve(current)[0]
    result = numbers(current, m, a, b)
    assert abs(va[clock.index(b)] / va[clock.index(a)] - 1 - result["cum"]) < 1e-8
    return va, result


def audit(d, info, tape, soxx, clock, cal, pools, dest):
    from outputs import write, make_daily, fit_diagnostic, desc
    from matched import controls, test_groups

    main = pools["lag1"][0]
    test_groups(controls(d, main, tape, soxx, cal, info), dest)
    rows, ledgers, reasons, sensitivity, extras = [], [], [], [], {}
    for label, opts in ACCESS.items():
        pair = d[d.rule.isin(("r1", "b50"))]
        pool, excluded = candidates(pair, tape, **opts)
        pools[label] = (pool, excluded)
        for r in ("b50", "r1"):
            trades, rejected = book(pool, info, r)
            skips = {k: v for k, v in excluded.items() if info.at[k, "rule"] == r}
            skips.update(rejected)
            assert len(trades) + len(skips) == (pair.rule == r).sum()
            reasons.extend(dict(scenario=label, rule=r, id=i, reason=v) for i, v in skips.items())
            ledgers.extend(desc(x, tape, label) for x in trades)
            extras[r + "_" + label] = clock.curve(trades)[0]
            for win, (a, b) in WINDOWS.items():
                tr = interval(trades, a, b)
                rows.append(dict(scenario=label, rule=r, window=win, **numbers(tr, tape, a, b)))
    write(dest, "access", rows)
    write(dest, "access_ledger", ledgers)
    write(dest, "access_rejected", reasons)
    for label, (pool, _) in pools.items():
        if label.startswith("ask"):
            for r in RULES:
                extras[r + "_" + label] = clock.curve(book(pool, info, r)[0])[0]
        if label == "chart":
            continue
        for r, filt in (("b50", "down60"), ("r1", "agree")):
            a0 = book(pool, info, r)[0]
            a1 = book(pool, info, r, lambda _: filt)[0]
            for win in ("h2", "q3", "q4", "recent", "roll", "m12"):
                a, b = WINDOWS[win]
                v0, s0 = quantify(a0, tape, clock, a, b)
                v1, s1 = quantify(a1, tape, clock, a, b)
                diff = clock.paired(v1, v0, a, b)
                sensitivity.append(
                    dict(
                        scenario=label,
                        rule=r,
                        screen=filt,
                        window=win,
                        **diff,
                        **{"base_" + k: v for k, v in s0.items()},
                        **{"alt_" + k: v for k, v in s1.items()},
                    )
                )
    write(dest, "posthoc", sensitivity)
    # 23:55 수동 정리에서 계획 자체로 거르는 토요일과 마지막 5분을 제외한 같은 모집단.
    controls_by_window = []
    for r in ("r1", "b50"):
        for lag, label in ((1, "manual"), (5, "manual5")):
            ref = pools[f"lag{lag}"][0]
            eligible = {t.id for t in pools[label][0]}
            same = book([x for x in ref if x.id in eligible], info, r)[0]
            hand = book(pools[label][0], info, r)[0]
            for win in ("h2", "q3", "q4", "recent", "roll", "m12"):
                a, b = WINDOWS[win]
                v0, s0 = quantify(same, tape, clock, a, b)
                v1, s1 = quantify(hand, tape, clock, a, b)
                controls_by_window.append(
                    dict(
                        rule=r,
                        lag=lag,
                        window=win,
                        **clock.paired(v1, v0, a, b),
                        **{"allowed_" + k: v for k, v in s0.items()},
                        **{"manual_" + k: v for k, v in s1.items()},
                    )
                )
    write(dest, "manual_control", controls_by_window)
    base = pd.read_csv(dest / "daily.csv")
    extra = make_daily(clock, cal, extras)
    assert base.session.equals(extra.session)
    wide = base.merge(extra, on="session", validate="one_to_one")
    assert wide.shape[1] == 112
    bias = dest / "bias.json"
    report = json.loads(bias.read_text(encoding="utf-8"))
    report["all_111"] = fit_diagnostic(wide)
    print(report["all_111"])
    bias.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write(dest, "daily_stress", extra)
