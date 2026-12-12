"""손익의 장세·연속 구간 의존도. 고정 원장을 분해할 뿐, 신호를 고르거나 거래를 다시 열지 않는다."""

import numpy as np
from sources import JUL, RULES, WINDOWS, Tape, stamp
from account import interval, numbers
from outputs import write
from replay import book

CRASH = stamp("10-29 16:00"), stamp("11-20 16:00")


def history(soxl, plan):
    j = int(soxl.dates.searchsorted(plan)) - 1
    assert j >= 20 and soxl.dates[j] < plan
    if soxl.dates[j - 20] < JUL:
        return "warmup", np.nan, None, None
    gain = soxl.daily[j] / soxl.daily[j - 20] - 1
    return "up" if gain > 0 else "flat_down", gain, int(soxl.dates[j - 20]), int(soxl.dates[j])


def remove_blocks(clock, curve, dates, win):
    start, end = WINDOWS[win]
    a, b = CRASH
    inside = dates[(dates >= start) & (dates < end)]
    left, right = inside.searchsorted([a, b])
    assert inside[left] == a and inside[right] == b
    size = right - left
    full = curve[clock.index(end)] / curve[clock.index(start)]
    at_close = curve[[clock.index(t) for t in inside]]
    blocks = at_close[size:] / at_close[:-size]
    without = full / blocks - 1
    assert abs((without[left] + 1) * blocks[left] - full) < 1e-10
    return dict(
        window=win,
        length=size,
        tests=len(blocks),
        carry=full - 1,
        crash=blocks[left] - 1,
        ex_crash=without[left],
        ex_mean=without.mean(),
        ex_worst=without.min(),
        ex_nonpositive=int((without <= 0).sum()),
    )


def run(temp, cal, m, clk, info, pools, notice, dest):
    soxl = Tape("SOXL", temp, cal)
    setups = {name: {r: book(pools[name][0], info, r)[0] for r in RULES} for name in ("lag1", "regular")}
    setups["notice_quote"] = notice
    tag, events = {}, []
    for row in info.itertuples():
        phase, gain, before, known = history(soxl, row.plan)
        tag[row.id] = phase
        events.append(
            dict(
                id=row.id,
                rule=row.rule,
                phase=phase,
                ret20=gain,
                before=before if before else "",
                known=known if known else "",
            )
        )
    grouped, removal = [], []
    for scenario, sets in setups.items():
        assert set(sets) == set(RULES)
        for r, trades in sets.items():
            for win in ("h2", "q3", "q4", "recent"):
                start, end = WINDOWS[win]
                total = interval(trades, start, end)
                part = 1.0
                for phase in ("warmup", "up", "flat_down"):
                    cohort = [q for q in total if tag[q.id] == phase]
                    score = numbers(cohort, m, start, end)
                    part *= 1 + score["cum"]
                    grouped.append(dict(rule=r, scenario=scenario, window=win, phase=phase, **score))
                assert abs(part - 1 - numbers(total, m, start, end)["cum"]) < 1e-9
        for r in (*RULES, "split"):
            curve = clk.portfolio(list(sets.values()))[0] if r == "split" else clk.curve(sets[r])[0]
            for win in ("h2", "q4"):
                item = remove_blocks(clk, curve, soxl.dates, win)
                removal.append(dict(scenario=scenario, rule=r, **item))
    write(dest, "soxl_prior", events)
    write(dest, "soxl_phase", grouped)
    write(dest, "leave_block", removal)
