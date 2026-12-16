"""Generate a standalone offline chart for the original stops and the same-fill alternatives."""

import json
import numpy as np
from model import HERE, Lab, lock, tape, mk, MAIN, read, END, LAST, OCT, DEC, MIN

NAMES = ("F150", MAIN, "F300", "slot_half_entry", "p100_lin_reset")
WINDOWS = ("Q4", "Q4plus", "DecPlus", "Q3")
KST = mk.kst


def packed(x, b, m, i):
    until = min(x.exit, b)
    count = int(m.ends.searchsorted(until, "right") - i)
    return dict(
        idx=count,
        when=KST(until)[5:],
        price=round(float(x.sold if x.exit <= b else m.mark(b)), 5),
        r=round(x.ret(m, b) * 100, 5),
        k=round(float(x.start), 4),
        sl=round(float(x.base - x.start * x.atr), 5),
        cause=x.why if x.exit <= b else "mark",
    )


def make(lab):
    m = lab.m
    signals = {s.t: s for s in lab.alerts[1]}
    actual = {key: {x.plan for x in lab.run(key)} for key in NAMES}
    samples = []
    for base in lab.run("F150"):
        if base.why != "stop":
            continue
        s = signals[base.plan]
        end = OCT if base.entry < OCT else END if base.entry < END else LAST
        assert base.exit <= end
        outcomes = []
        for key in NAMES:
            x = lab.one(s, key)
            assert x.t1 == base.t1 and x.t2 == base.t2 and x.paid == base.paid
            row = packed(x, end, m, s.i)
            row["held"] = s.t in actual[key]
            if key == "p100_lin_reset":
                start = s.i + 1
                j = start + row["idx"] - 1
                _, w = lab.widths(key, lab.t.searchsorted(s.t), start, j, 1)
                changes = np.flatnonzero(np.abs(np.diff(w, prepend=x.start)) > 1e-12)
                row["edits"] = [[int(u) + 2, round(float(x.base - w[u] * x.atr), 5)] for u in changes]
                assert len(changes) == x.updates or x.exit > end
            outcomes.append(row)
        j = s.i + max(r["idx"] for r in outcomes)
        sl = slice(s.i, j)
        path = (
            np.column_stack(
                (
                    (m.ends[sl] - base.entry) // MIN,
                    np.rint(m.l[sl] * 1e4),
                    np.rint(m.h[sl] * 1e4),
                    np.rint(m.c[sl] * 1e4),
                )
            )
            .astype("int64")
            .tolist()
        )
        samples.append(
            dict(
                signal=KST(base.plan)[5:],
                entry=KST(base.entry)[5:],
                start=int(base.entry // MIN),
                close=round(float(base.base), 5),
                paid=round(float(base.paid), 5),
                atr=round(float(base.atr), 5),
                t1=round(float(base.t1), 5),
                t2=round(float(base.t2), 5),
                p=round(lab.p.loc[s.t, "p100"] * 100),
                slot=round(lab.p.loc[s.t, "slot"] * 100),
                q3=bool(base.entry < OCT),
                dec=bool(base.entry >= DEC),
                extra=bool(base.entry >= END),
                data=path,
                outcomes=outcomes,
            )
        )
    assert len(samples) == 106
    return samples


def main():
    digest = lock()
    lab = Lab(tape())
    stats = read(HERE / "summary.csv").set_index(["period", "method"])
    risk = read(HERE / "risk_matched.csv").set_index(["period", "method"])
    summary = {}
    for p in WINDOWS:
        summary[p] = []
        for key in NAMES:
            row = stats.loc[(p, key)]
            summary[p].append(
                [
                    int(row.n),
                    round(float(row["cum"]) * 100, 2),
                    round(float(row.mdd) * 100, 2),
                    round(float(risk.loc[(p, key), "risk_matched"]) * 100, 2),
                ]
            )
    packed_data = json.dumps(
        dict(items=make(lab), summary=summary),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    template = (HERE / "screen.html.in").read_text(encoding="utf-8")
    html = template.replace("@@HASH@@", digest).replace("@@DATA@@", packed_data)
    assert "@@" not in html and len(html.encode()) < 10_000_000
    (HERE / "review.html").write_bytes(html.encode())
    print("review.html", len(html.encode()))


if __name__ == "__main__":
    main()
