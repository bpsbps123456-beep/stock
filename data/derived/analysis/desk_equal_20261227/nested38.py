"""A five-name reference calendar controls how often four actual slots are funded."""

from functools import lru_cache
from dataclasses import replace

from core38 import Desk, MAIN, NOV, LIVE, TIMES, PRIOR, HERE, plan, Rule, Plan, BASE
from stress37 import desk_prices
from lock38 import LOCK, manifest, verify

EXTENDED = HERE / "sensitivity_manifest.json"
DROPS = tuple(f"drop{k}_25" for k in range(1, 6))
KEYS = (*MAIN, *DROPS, "extra_clock", "skip_same")


def verified():
    verify()
    return manifest.sha12(manifest.verify(EXTENDED))


class Matched(Desk):
    def __init__(self):
        super().__init__()
        self.reference = {}

    def select(self, t, r, was):
        if r.mod.startswith("track_"):
            g = self.rows[t]
            names, change = self.reference[r.mod][t]
            if change:
                return tuple(sorted(sorted(names, key=lambda k: (g[k].rank, k))[:4]))
            return tuple(was)
        return super().select(t, r, was)

    def weights(self, t, r, names):
        if r.mod.startswith("track_") or r.mod == "reset":
            assert len(names) == 4
            return {s: 0.25 for s in names}
        return super().weights(t, r, names)

    @lru_cache(None)
    def experiment(self, k, start, paper=False):
        origin = "cash" if paper else "keep"
        if k not in ("extra_clock", "skip_same"):
            return plan(k, origin, start)
        # The selection at t depends solely on the reference roster transition
        # that can be computed at t-1. No return, fill or closing quote is used.
        q = plan("five", origin, start)
        f = self.single(q, 0).loc[start:]
        assert all(self.off[t] for t in f.index)
        if k == "skip_same":
            tag = f"track_{start}_{int(paper)}"
            self.reference[tag] = {
                t: (tuple(f.at[t, "names"].split()), bool(f.at[t, "changed"])) for t in f.index
            }
            return Plan(
                events=((start, Rule(n=4, mod=tag)),), start=start if paper else "", preserve=True
            )
        # "reset" means refresh the target even when the real four-name list
        # is unchanged. preserve=True prevents wiping the old eligible names.
        transitions = []
        prev = None
        for day, change in f.changed.items():
            r = replace(BASE, n=4, mod="reset" if change else "equal")
            if r != prev:
                transitions.append((day, r))
                prev = r
        return Plan(events=tuple(transitions), start=start if paper else "", preserve=True)


def accounts():
    m = Matched()
    desk = Matched()
    desk_prices(desk)
    return m, desk


def requests(m, desk):
    for day in m.days:
        if day < NOV:
            continue
        for k in KEYS:
            for j in TIMES:
                yield m, m.experiment(k, day), j, day
    for k in KEYS:
        yield desk, desk.experiment(k, LIVE, True), 0, LIVE


def collect():
    if EXTENDED.exists():
        return verified()
    from pathlib import Path
    import tempfile
    from collect37 import inventory, known_quotes, table, confirm, Get
    from stress37 import get_proof
    import pandas as pd

    temp = Path(tempfile.gettempdir()) / "gbrc_equal_38"
    temp.mkdir(exist_ok=True)
    m, desk = accounts()
    x = Get()
    trials = list(requests(m, desk))
    print("trials per fill", len(trials), flush=True)
    prior = get_proof(True)
    known = known_quotes()
    for (_, k, _, _), (_, _, first, b1, last, b2, _, _) in prior.items():
        for day, bid in ((first, b1), (last, b2)):
            assert known.setdefault((k, day), bid) == bid
    bases = [m.experiment(k, t) for t in m.days if t >= NOV for k in ("four", "five")]
    bases.extend(plan(k, "cash", LIVE) for k in ("four", "five"))
    extra = table("supplement", PRIOR) + table("switch_quotes", HERE)
    bars, activation = inventory(m, x, bases, NOV, work=temp, activation_rows=extra)
    print("existing", len(prior), len(known), flush=True)
    more = confirm(x, bars, activation, known, prior, trials, temp / "cross.json", True)
    receipt = HERE / "extra_fills.csv"
    columns = "day ticker minute cents active_bid lag first first_bid last last_bid checked qualifying".split()
    pd.DataFrame([(*k, *v) for k, v in sorted(more.items())], columns=columns).to_csv(
        receipt, index=False, lineterminator="\n"
    )
    manifest.write(
        EXTENDED,
        [LOCK, receipt, HERE / "EXTENSION.md", PRIOR / "collect37.py"],
        provider="Supplementary SIP minute highs and consolidated bid evidence for the nested five-stock clock; same period through 24 December.",
    )
    EXTENDED.write_bytes(EXTENDED.read_bytes().replace(b"\r\n", b"\n"))
    return verified()


if __name__ == "__main__":
    print(collect())
