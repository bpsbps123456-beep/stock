"""Post hoc diagnostics only. The shifted sequences are untradeable controls and cannot be selected."""

from collections import Counter
import numpy as np
from model import Lab, lock, tape, mk, MAIN, SPANS, END, save, performance

SLOT = "slot_half_entry"


def rotations(lab, key, period):
    a, b = SPANS[period]
    s = [x for x in lab.alerts[1] if a <= lab.m.t[x.i] < b]
    ix = lab.t.searchsorted([x.t for x in s])
    widths = lab.mult[key.rsplit("_", 1)[0]][ix]
    shifted = np.zeros(len(lab.t))
    lab.mult["control"] = shifted

    def value(i):
        shifted[ix] = np.roll(widths, i)
        book = lab.run("control_entry", lo=a, hi=b)
        assert all(a <= x.entry < b for x in book)
        return np.prod([1 + x.ret(lab.m, b) for x in book]) - 1

    actual = value(0)
    ref = performance(lab.run(key), lab.m, period)["cum"]
    assert abs(actual - ref) < 1e-10
    control = np.array([value(i) for i in range(1, len(s))])
    del lab.mult["control"]
    return dict(
        period=period,
        method=key,
        signals=len(s),
        mean_k=widths.mean(),
        count_wide=(widths == 3.0).sum(),
        observed=actual,
        rotations=len(control),
        median=np.median(control),
        mean=control.mean(),
        minimum=control.min(),
        maximum=control.max(),
        at_least=(control >= actual - 1e-10).sum(),
        at_least_share=(control >= actual - 1e-10).mean(),
    )


def regime(lab):
    pool = {s.t: s for s in lab.alerts[1]}
    rows = []
    for period in ("Q3", "Q4", "Oct", "Nov", "Dec", "extra", "DecPlus"):
        a, b = SPANS[period]
        orig = [x for x in mk.interval(lab.run("F150"), a, b) if x.exit <= b and x.why == "stop"]
        for label in ("lower", "upper", "all"):
            part = [
                x
                for x in orig
                if label == "all" or (lab.p.loc[x.plan, "slot"] >= 0.5) == (label == "upper")
            ]
            ys = [lab.one(pool[x.plan], "F300") for x in part]
            counts = Counter(
                "gain"
                if y.ret(lab.m, b) > 0
                else "more_loss"
                if y.ret(lab.m, b) < x.ret(lab.m, b) - 1e-10
                else "less_or_equal"
                for x, y in zip(part, ys)
            )
            rows.append(
                dict(
                    period=period,
                    group=label,
                    stops=len(part),
                    gain=counts["gain"],
                    more_loss=counts["more_loss"],
                    less_or_equal=counts["less_or_equal"],
                )
            )
    save("regime", rows)
    return rows


def common(lab):
    """Keep monetary exposure to the chosen initial stop equal to the original, with unused capital idle."""
    out = []
    for name in ("F150", "F225", "F300", MAIN, "p100_lin_reset", SLOT):
        book = lab.run(name)
        for key in ("Q3", "Q4", "Dec", "DecPlus", "Q4plus"):
            a, b = SPANS[key]
            xs = mk.interval(book, a, b)
            base = np.array([x.paid - x.base + 1.5 * x.atr for x in xs])
            wider = np.array([x.paid - x.base + x.start * x.atr for x in xs])
            # No positive original risk if a gap put entry below the old stop. Skip that exposure.
            weights = np.clip(base / wider, 0, 1)
            returns = np.array([x.ret(lab.m, b) for x in xs])
            out.append(
                dict(
                    period=key,
                    method=name,
                    n=len(xs),
                    skipped=int((weights == 0).sum()),
                    mean_fraction=weights.mean(),
                    full=np.prod(1 + returns) - 1,
                    risk_matched=np.prod(1 + weights * returns) - 1,
                )
            )
    save("risk_matched", out)


def main():
    lock()
    lab = Lab(tape())
    rows = [
        rotations(lab, key, period) for period in ("Q3", "Q4", "Dec", "DecPlus") for key in (MAIN, SLOT)
    ]
    save("rotations", rows)
    print(*rows, sep="\n")
    print(regime(lab)[:6])
    common(lab)
    print("4Q tradeable", sum(SPANS["Q4"][0] <= s.t < END for s in lab.alerts[1]))


if __name__ == "__main__":
    main()
