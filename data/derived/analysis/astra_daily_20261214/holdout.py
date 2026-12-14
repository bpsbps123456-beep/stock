"""One extra day kept separate from all leaderboards.
lock: knows Friday and the 180 minutes ending Mon 00:00 ET.
open: grades only after 09:30. finish: marks a separate fresh account through 20:00.
"""

import json
import sys
import numpy as np
import pandas as pd
from market import (
    MIN,
    END,
    MONDAY,
    LOCK,
    HERE,
    save,
    seal,
    read,
    write_json,
    prior,
    extra_bars,
    extend,
    kst,
    et,
    numbers,
)
from rules import Engine, BASE, Spec
from forecasts import locked, MODELS, Decisions, INPUTS, classify
from risk_vote import RISK, risk
from grid import read_picks
from blind import SNAP
from gbrc import manifest

CUT = MONDAY + 180 * MIN
OPEN = MONDAY + 570 * MIN
CLOSE = MONDAY + 960 * MIN
LAST = MONDAY + 1200 * MIN
PLAN = HERE / "holdout_manifest.json"
EARLY = HERE / "open_manifest.json"
FULL = HERE / "finish_manifest.json"


def register():
    day, _ = locked()
    direct = risk()
    if not PLAN.exists():
        assert pd.Timestamp.now(tz="UTC").value < CUT, "The registration must precede 03:00 ET"
        e = Engine(prior.tape("SOXS"))
        fixed = read_picks()["all"]
        rules = {
            "base": BASE.tag,
            "wide": Spec(sl=3).tag,
            "fixed": fixed["fixed"],
            "rolling": fixed["rolling"][-1],
        }
        assert all(Spec.parse(k).gate in ("clear", "all", "htf", "strong") for k in rules.values())
        arms = [BASE, Spec(sl=0.75), Spec(sl=3)]
        z = np.column_stack([e.daily(e.simulate(a)) for a in arms])
        for look in (20, 40, 60):
            idx = int((np.prod(1 + z[-look:], axis=0) - 1).round(12).argmax())
            rules["day" + str(look)] = arms[idx].tag
        y = day[day.cutoff == MONDAY].iloc[0]
        p = direct[direct.cutoff == MONDAY].iloc[0]
        assert y.id == p.id and y.last_label < MONDAY
        plan = dict(
            id=y.id,
            cutoff=int(MONDAY),
            after=int(CUT),
            horizon=int(OPEN),
            end=int(LAST),
            previous_session=int(END),
            rules=rules,
            models=list(MODELS),
            risk_id=p.id,
            evaluation="Keep frozen midnight forecasts. Grade from 00:05 and, separately, 03:00 until 09:30. New strategy sleeve flat at 03:00 until 20:00. No fully historical combination with prior peers.",
        )
        write_json(plan, "holdout_plan.json")
    seal(
        PLAN,
        [
            LOCK,
            SNAP,
            INPUTS,
            RISK,
            HERE / "holdout_plan.json",
            HERE / "picks.json",
            HERE / "FOLLOWUP.md",
        ],
        "SOXS 2026-12-14 ET. Outcomes not accessed at registration. All historical selections end Friday.",
    )
    obj = manifest.verify(PLAN)
    assert pd.Timestamp(obj["created_at"]).value < CUT
    plan = json.loads((HERE / "holdout_plan.json").read_bytes())
    assert plan["after"] == CUT and plan["end"] == LAST
    return day, plan


def collect(filename, start, end):
    target = HERE / filename
    if not target.exists():
        assert pd.Timestamp.now(tz="UTC").value >= end
        z = extra_bars(start, end)
        if z.t.max() < end - 3 * MIN or z.t.min() > start + 3 * MIN:
            raise ValueError(
                "Provider has not supplied the requested boundary. Retry after publication."
            )
        if start == MONDAY:
            assert {MONDAY + 5 * MIN, CUT, OPEN}.issubset(z.t)
        save(z, filename)
    df = read(filename)
    assert df.t.between(start, end - MIN).all() and (df.t.diff().dropna() > 0).all()
    return df


def get_tape(finish):
    data = collect("open_prices.csv", MONDAY, OPEN + MIN)
    seal(
        EARLY,
        [PLAN, HERE / "open_prices.csv"],
        "SOXS SIP adjusted 1-minute prices ET 00:00 through the 09:30 opening minute, blind extra day.",
    )
    if finish:
        tail = collect("finish_prices.csv", OPEN + MIN, LAST)
        seal(
            FULL,
            [EARLY, HERE / "finish_prices.csv"],
            "SOXS SIP adjusted 1-minute prices from 09:31 to before 20:00 ET.",
        )
        data = pd.concat([data, tail], ignore_index=True)
    return extend(prior.tape("SOXS"), pd.concat([read("before_open.csv"), data], ignore_index=True))


def test_direction(m, day, finish):
    today = day[day.cutoff == MONDAY].iloc[0]
    out = []
    for start in (MONDAY + 5 * MIN, CUT):
        i = m.first_open(start, wait=1)
        assert i >= 0
        for end in [OPEN, CLOSE] if finish else [OPEN]:
            j = m.first_open(end, wait=1)
            assert j >= 0
            pct = m.o[j] / m.o[i] - 1
            for key in MODELS:
                p = today[key]
                side = classify(p)
                hit = float(side == np.sign(pct)) if side and pct else np.nan
                out.append(
                    dict(
                        model=key,
                        decision=side,
                        up=p,
                        start_et=et(start),
                        end_et=et(end),
                        start=kst(start),
                        end=kst(end),
                        paid=m.o[i],
                        sold=m.o[j],
                        actual=pct,
                        account=pct if side == 1 else 0,
                        correct=hit,
                        prospective=start == CUT,
                    )
                )
    return pd.DataFrame(out)


def test_rules(m, day, plan):
    assert m.ends[-1] <= LAST
    e = Engine(m, peers=False, end=LAST)
    pool = {k: e.simulate(Spec.parse(t), lo=CUT) for k, t in plan["rules"].items()}
    for key in ("chat", "gemma", "logit", "always", "score", "hour"):
        dec = Decisions.from_table(day, key)
        for mode in ("review", "stop"):
            opts = dec.options(BASE, mode, m)
            # The only decision of this separate session predates its 03:00 initial flat account.
            opts["force"] = None
            pool[key + "_" + mode] = e.simulate(BASE, lo=CUT, **opts)
    results = []
    deals = []
    for key, xs in pool.items():
        results.append(dict(rule=key, **numbers(xs, m, CUT, LAST)))
        for x in xs:
            deals.append(
                dict(
                    rule=key,
                    plan=kst(x.plan),
                    entry=kst(x.entry),
                    exit=kst(x.exit),
                    paid=x.paid,
                    sold=x.sold,
                    ret=x.ret(m, LAST),
                    reason=x.why,
                )
            )
    save(results, "extra_day.csv")
    save(
        pd.DataFrame(
            deals, columns=["rule", "plan", "entry", "exit", "paid", "sold", "ret", "reason"]
        ),
        "extra_ledger.csv",
    )
    return results


if __name__ == "__main__":
    day, plan = register()
    if sys.argv[-1] in ("open", "finish"):
        finish = sys.argv[-1] == "finish"
        m = get_tape(finish)
        outcomes = test_direction(m, day, finish)
        save(outcomes, "extra_direction.csv" if finish else "extra_open.csv")
        print(outcomes[outcomes.prospective].round(4).to_string(index=False))
        if finish:
            print(
                pd.DataFrame(test_rules(m, day, plan))[
                    ["rule", "n", "pending", "cum", "mdd"]
                ].round(4)
            )
