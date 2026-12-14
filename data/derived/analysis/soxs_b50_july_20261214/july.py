"""Chronological checks on the combined set of previously tested SOXS exits."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from cohort import EXITS, DOWN, RESULTS, SPEC, FOCUS, table, timeline
from exits import JUL, EPS, WINDOWS, RULE, days, kst
from backtest import MONTHS
from forward import CHECKS
from compare_exits import stats, base_diff, diagnostics, json_save
from focus import rolling
from outputs import write

FAMILIES = ("standard", "fine", "turn", "time", "turn8", "both", "adaptive", "combined")
WINDOW_MAP = {
    "h2": WINDOWS["h2"],
    "q3": WINDOWS["q3"],
    "q4": WINDOWS["q4"],
    "roll": WINDOWS["roll"],
}
TRACK = (
    "n",
    "pending",
    "cum",
    "mdd",
    "win",
    "worst",
    "cost10",
    "cost25",
    "tp",
    "stops",
    "turns",
    "closed_mdd",
    "worst5",
)


def annual_spec():
    for name, r in SPEC.items():
        p = r.stop
        yield dict(
            code=name,
            family=r.family,
            bp=r.bp,
            confirm=r.hold,
            initial=p.initial,
            mid=p.mid,
            final=p.final,
            minute1=p.first,
            minute2=p.second,
            focus=name in FOCUS,
        )


def in_family(code, family):
    if code == "F0":
        return False
    p = SPEC[code]
    if family == "combined":
        return True
    if family == "standard":
        return p.family == "fixed" and (p.stop.initial * 2).is_integer()
    if family == "fine":
        return p.family == "fixed"
    if family == "adaptive":
        return p.family != "fixed"
    return p.family == family


def choose(rows, group, min_actions=0):
    floor = rows["F0"]["cum"] * 0.5
    choices = {}
    for code, r in rows.items():
        if not in_family(code, group) or r["n"] - r["pending"] < 5 or r["actions"] < min_actions:
            continue
        if r["cum"] > 0 and r["cum"] >= floor:
            choices[code] = tuple(round(float(r[k]), 12) for k in ("mdd", "worst", "cum"))
    if not choices:
        return "F0", 0, 0
    chosen = max(choices, key=choices.get)
    return chosen, len(choices), sum(v == choices[chosen] for v in choices.values())


def bench(row, plain, eight):
    return dict(
        **base_diff(row, plain, eight),
        beats_both=row["cum"] > eight["cum"] + EPS and row["mdd"] > eight["mdd"] + EPS,
        delta8=row["cum"] - eight["cum"],
        risk8=row["mdd"] - eight["mdd"],
    )


def account(sim, plan, a, b, mode="main", detail=False):
    book = sim.run(plan, mode=mode, start=a, end=b)
    return stats(book, sim.tape, a, b, detail)


def checks_against_past(rows, old, keys):
    compare = rows.set_index(keys).loc[old.set_index(keys).index]
    cols = [
        k
        for k in TRACK
        if k in old.columns and (k not in ("closed_mdd", "worst5") or old[k].notna().all())
    ]
    np.testing.assert_allclose(
        compare[cols].to_numpy(float), old[cols].to_numpy(float), atol=EPS, rtol=0, equal_nan=True
    )
    return len(old) * len(cols)


def plans(sim, out):
    selected, raw, training = [], {}, []
    for label, spans in CHECKS.items():
        for a, b, c in spans:
            values = {name: account(sim, name, a, b) for name in SPEC}
            when = dict(window=label, start=kst(a), until=kst(b), test_until=kst(c))
            for code, r in values.items():
                training.append(
                    dict(
                        **when,
                        code=code,
                        **{k: r[k] for k in ("n", "pending", "actions", "mdd", "worst", "cum")},
                    )
                )
            for group in FAMILIES:
                for minimum in (0, 3):
                    pick, n, ties = choose(values, group, minimum)
                    raw.setdefault((label, group, minimum), []).append((b, c, pick))
                    r = values[pick]
                    selected.append(
                        dict(
                            **when,
                            family=group,
                            minimum=minimum,
                            code=pick,
                            eligible=n,
                            tied=ties,
                            **{k: r[k] for k in ("n", "pending", "actions", "mdd", "worst", "cum")},
                        )
                    )
        print("선발", label, raw[label, "combined", 0], flush=True)
    write(out, "training", training)
    write(out, "choices", selected)
    return raw


def forward(sim, plan_map, mode="main"):
    rows = []
    for (label, group, minimum), plan in plan_map.items():
        a, b = WINDOW_MAP[label]
        ref, eight, row = (account(sim, name, a, b, mode, True) for name in ("F0", "F8", plan))
        rows.append(
            dict(
                window=label,
                family=group,
                minimum=minimum,
                code="/".join(p[-1] for p in plan),
                mode=mode,
                **row,
                **bench(row, ref, eight),
            )
        )
    return pd.DataFrame(rows)


def confirm_selection(choices):
    prior = table(EXITS, "validation")
    prior["family"] = prior["family"].replace({"all": "adaptive"})
    prior["code"] = prior.code.str.replace("|", "/", regex=False)
    fixed = table(DOWN, "validation")
    fixed["code"] = fixed.pct.map(
        lambda p: "/".join("F" + v.replace(".", "p") for v in p.split("|"))
    )
    fixed["minimum"] = 0
    keys = ["window", "family", "minimum", "code"]
    return sum(checks_against_past(choices, p, keys) for p in (prior, fixed))


def portions(nav, clock, book):
    """Monthly earnings compound to the original account. Never reopen held trades."""
    result = []
    for month, (a, b) in enumerate(zip(MONTHS[:-1], MONTHS[1:], strict=True), 7):
        path = nav[clock.index(a) : clock.index(b) + 1]
        start = sum(x.entry < a < x.exit for x in book)
        end = sum(x.entry < b < x.exit for x in book)
        new = sum(a <= x.entry < b for x in book)
        closed = sum(a < x.exit <= b for x in book)
        assert start + new == end + closed and start <= 1 and end <= 1
        result.append(
            dict(
                month=month,
                entries=new,
                exits=closed,
                carry_in=start,
                carry_out=end,
                cum=path[-1] / path[0] - 1,
                mdd=(path / np.maximum.accumulate(path)).min() - 1,
                since_july=path[-1] - 1,
            )
        )
    assert abs(np.prod([1 + q["cum"] for q in result]) - nav[-1]) < EPS
    return result


def profile(nav, ix):
    draw = nav / np.maximum.accumulate(nav) - 1.0
    lows = np.minimum.reduceat(draw[1:], ix[:-1])
    assert ix[-1] == len(nav) - 1
    return dict(
        deep_days=int((lows <= -0.1 + EPS).sum()),
        deep5_days=int((lows <= -0.05 + EPS).sum()),
        end_dd=draw[-1],
        minutes_under10=int((draw[1:] <= -0.10 + EPS).sum()),
    )


def primary(sim, calendar, out):
    dates, ix = days(calendar)
    metrics, daily, months, windows = [], {}, [], []
    bases = {
        window: [account(sim, ref, a, b) for ref in ("F0", "F8")]
        for window, (a, b) in WINDOW_MAP.items()
    }
    for i, (code, spec) in enumerate(SPEC.items()):
        book = sim.run(code)
        nav = sim.clock.curve(book)[0]
        daily[code] = nav[ix[1:]] / nav[ix[:-1]] - 1
        for row in portions(nav, sim.clock, book):
            months.append(dict(code=code, **row))
        windows.append(dict(code=code, **rolling(sim, nav, dates, ix, JUL)))
        for window, (a, b) in WINDOW_MAP.items():
            if window == "h2":
                row = stats(book, sim.tape, a, b, True)
                assert not row["pending"] and abs(row["cum"] - (nav[-1] - 1)) < EPS
                draw = nav / np.maximum.accumulate(nav) - 1
                assert abs(draw.min() - row["mdd"]) < EPS
                row.update(profile(nav, ix))
            else:
                row = account(sim, code, a, b)
            metrics.append(
                dict(
                    window=window,
                    code=code,
                    family=spec.family,
                    **row,
                    **bench(row, *bases[window]),
                )
            )
        if i % 250 == 249:
            print("7월 및 월별 재생", i + 1, flush=True)
    data = pd.DataFrame(metrics)
    write(out, "accounts", data)
    write(out, "monthly", months)
    write(out, "rolling20", windows)
    previous = table(EXITS, "grid")
    previous = previous[previous.window.isin(WINDOW_MAP)]
    old = table(DOWN, "chart")
    old = old[old.window.isin(WINDOW_MAP)].copy()
    old["code"] = old.pct.map(lambda p: "F" + f"{p:g}".replace(".", "p"))
    matched = sum(checks_against_past(data, v, ["window", "code"]) for v in (previous, old))
    frame = pd.DataFrame(daily, index=dates)
    prev_daily = table(EXITS, "daily").set_index("session")
    assert tuple(prev_daily.index) == tuple(dates.strftime("%Y-%m-%d"))
    np.testing.assert_allclose(frame[list(RULE)].values, prev_daily.values, rtol=0, atol=EPS)
    frame.to_csv(
        out / "daily.csv", index_label="session", lineterminator="\n", float_format="%.17g"
    )
    assert np.array_equal(
        frame.values,
        pd.read_csv(out / "daily.csv", index_col=0, float_precision="round_trip").values,
    )
    return data, dict(
        previous_cells=matched, daily_cells=prev_daily.size, main=diagnostics(frame, "T8a180", 10)
    )


def main(source, out):
    out.mkdir(exist_ok=True, parents=True)
    with timeline(source) as (sim, _, cal, info):
        write(out, "rules", list(annual_spec()))
        training = plans(sim, out)
        selected = forward(sim, training)
        info["previous_forward_cells"] = confirm_selection(selected)
        write(out, "forward", selected)
        results, counts = primary(sim, cal, out)
        info.update(counts)
        h = results[results.window == "h2"]
        info.update(
            row_count=len(h),
            executions=int(h.n.sum()),
            passing=h[h.pass_base].code.tolist(),
            better_than_8=int(h.beats_both.sum()),
        )
        print("기존 결과 대조", info["previous_cells"], "항목", info["main"]["summary"], flush=True)
        print("전체 기간 통과", info["passing"], flush=True)
        json_save(out, "checks", info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    main(args.source, args.out)
