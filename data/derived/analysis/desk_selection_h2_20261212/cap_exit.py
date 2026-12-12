"""Apply the four previously defined exits to the same five-stock selections."""

from cap import LEAD, attach, plan, verify
from selection import Features, Spec, save, setup, table
from evaluate import attach_highs, realize, SALES, summarize
from experiment import independent
from exits import HOLD
import numpy as np


def main():
    print(verify())
    p = setup()
    x = Features(p)
    attach(p)
    attach_highs(p)
    results = []
    for start in (0, *independent(p)):
        last = None
        for a in (LEAD, Spec("all", "large", "rv", "buffer", 5)):
            src = plan(x, a, start or None)
            names = {i: set(w) for i, w in src.items()}
            if last:
                assert names == last
            last = names
            for rule in (HOLD, *SALES):
                for method in ("open", "quote"):
                    paths = realize(p, src, method, rule, detail=True)
                    out = summarize(p, a.name, start, [src], method, rule, [[r] for r in paths])
                    results.extend(out)
    r = save("cap_exit", results)
    assert not r.missing_high.max()
    for name, start in (("cap_evaluation", True), ("cap_starts", False)):
        a = r[(r.exit == "hold") & ((r.start == "carry") == start)]
        z = a.merge(table(name), on=["name", "method", "start", "window", "exit"], validate="1:1")
        assert len(a) == len(z)
        for key in ("ret", "dd", "turn", "fee25"):
            np.testing.assert_allclose(z[key + "_x"], z[key + "_y"], atol=1e-10)
    print("5-stock sensitivity", len(r), "missing", r.missing_high.max())


if __name__ == "__main__":
    main()
