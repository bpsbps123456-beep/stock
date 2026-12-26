"""Fixed pathways for the five December comparisons. No live desk writes."""

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from itertools import product
from functools import lru_cache
import tempfile

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "desk_recovery_20261226"
ROOT = HERE.parents[3]
sys.path[:0] = [str(PREV), str(ROOT)]
from depth import (  # noqa: E402
    Market,
    Rule,
    BASE,
    OPTIONS,
    TIMES as TIMES,
    load,
    average as average,
    ret as ret,
    score as score,
    manifest,
    pd,
)
from exits import rules as exits  # noqa: E402
from study import weeks as weeks, dd as dd  # noqa: E402
from bias import describe as describe  # noqa: E402

FIRST = "2026-12-01"
NOV = "2026-11-02"
LIVE = "2026-12-14"
END = "2026-12-24"
INPUTS = HERE / "inputs_manifest.json"
TEMP = Path(tempfile.gettempdir()) / "gbrc_dec_five_37"
PATHS = {
    "A": (33, "November"),
    "B": (33, "moving"),
    "C": (35, "JulyNov"),
    "D": (35, "November"),
    "E": (35, "moving"),
    "F": (33, "JulyNov"),
}
LABELS = {
    "A": "4개·25위",
    "B": "4개·20위·재편입 제한",
    "C": "상승 후 익절 해제·그 외 1배",
    "D": "상승 후 익절 해제·그 외 0.8배",
    "E": "D와 같은 규칙·두 달 이동",
    "F": "5개·35위",
}
KEYS = {
    "A": "pair.4.25.1.equal",
    "B": "pair.4.20.1.lock",
    "C": "pair.5.25.1.if_day_0_1",
    "D": "pair.5.25.1.if_day_0_0.8",
    "E": "pair.5.25.1.if_day_0_0.8",
    "F": "pair.5.35.1.base",
}
LOOKUP = {**OPTIONS, **{r.key: r for r in exits()}}
CHOICE = {key: LOOKUP[v] for key, v in KEYS.items()}
UNIQUE = "ABCD"
STRESS = ("usual", "first", "retry", "better")
WEIGHTS = (0, 1, 5, 15)


@dataclass(frozen=True)
class Policy(Rule):
    # Different epochs enforce the same rebuild date even if the rule is unchanged.
    epoch: str = ""
    conditional: str = ""


def phase(rule, when):
    return Policy(**dict(vars(rule), epoch=when))


@dataclass(frozen=True)
class Plan:
    initial: Rule = BASE
    events: tuple = ()
    start: str = ""
    preserve: bool = False
    omit: str = ""
    omit_from: str = FIRST

    def params(self, days):
        return dict(
            start=days.index(self.start) if self.start else 0,
            schedule={days.index(day): v for day, v in self.events} or None,
            preserve=self.preserve,
        )


def fixed(r, start=""):
    return Plan(initial=r, start=start)


def switch(r, when=FIRST, keep=False):
    return Plan(events=((when, phase(r, when)),), preserve=keep)


def raw(name):
    gen, method = PATHS[name]
    table = read(f"choices{gen}")
    rows = table[table.method == method]
    assert rows.iloc[-1].rule == KEYS[name]
    return Plan(events=tuple((r.day, LOOKUP[r.rule]) for r in rows.itertuples()))


def rebuild(p):
    return Plan(events=tuple((day, phase(BASE, day)) for day, _ in p.events))


def matched(p):
    return Plan(events=p.events[:-1] + ((FIRST, phase(BASE, FIRST)),))


def cases():
    out = {"live": Plan(), "reset": switch(BASE), "moving_reset": rebuild(raw("B"))}
    for k in PATHS:
        orig = raw(k)
        out["raw" + k] = orig
        out["match" + k] = matched(orig)
        out["switch" + k] = switch(CHOICE[k])
        out["fixed" + k] = fixed(CHOICE[k])
        if k in "BE":
            out["hold" + k] = Plan(events=orig.events[:-1])
        if k in "CD":
            out["keep" + k] = switch(CHOICE[k], keep=True)
    return out


def factors():
    x = {}
    for n, h, lock, take in product((4, 5), (20, 25), (0, 1), ("all", "up1", "up08")):
        x[f"{n}_{h}_{lock}_{take}"] = Policy(
            n=n,
            keep=h,
            mod="lock" if lock else "base",
            conditional={"all": "", "up1": "if_day_0_1", "up08": "if_day_0_0.8"}[take],
        )
    x.update(
        equal=Rule(mod="equal"),
        all08=Rule(take=0.8),
        off=Rule(take=0),
        down_off=Rule(mod="if_day_1_0"),
        long=CHOICE["F"],
    )
    assert len(x) == 29
    return x


@lru_cache(None)
def read(name):
    return pd.read_csv(PREV / (name + ".csv"), index_col=0, float_precision="round_trip")


def save(frame, name, index=True):
    frame.to_csv(HERE / (name + ".csv"), index=index, float_format="%.12g", lineterminator="\n")


def verify_inputs():
    for name in (
        "inputs",
        "quote",
        "completion",
        "transition",
        "exit",
        "proof",
        "review",
        "adoption",
    ):
        manifest.verify(PREV / (name + "_manifest.json"))
    if INPUTS.exists():
        return manifest.sha12(manifest.verify(INPUTS))
    raise FileNotFoundError("No fixed input inventory. See BRIEF.md.")


class Book(Market):
    def __init__(self):
        super().__init__()
        self.quotes = load().quotes
        for path in [HERE / "supplement.csv"]:
            if path.exists():
                for r in pd.read_csv(path).itertuples():
                    key = r.day, r.ticker, r.minute
                    assert key not in self.quotes
                    self.quotes[key] = (r.bid, r.ask)
        self.skip = None
        self.start_skip = None

    def factor(self, r, t, k, prior, losing):
        if getattr(r, "conditional", ""):
            r = replace(r, mod=r.conditional)
        return super().factor(r, t, k, prior, losing)

    def weights(self, t, r, names):
        w = super().weights(t, r, names)
        if self.skip and t >= self.start_skip:
            w.pop(self.skip, None)
        return w

    def single(self, p, j, **kw):
        self.skip, self.start_skip = p.omit, p.omit_from
        try:
            return self.run(
                p.initial, quote=j, clock=25 if j == 15 else 15, **p.params(self.days), **kw
            )
        finally:
            self.skip = self.start_skip = None


def focus():
    plans = cases()
    return {k: v for k, v in plans.items() if not k.startswith("fixed")} | {
        "fresh" + k: fixed(r, LIVE)
        for k, r in {"0": BASE, **{k: CHOICE[k] for k in UNIQUE}}.items()
    }


def extras():
    panel = factors()
    return {
        k: panel[n]
        for k, n in {
            "equal": "equal",
            "lock": "5_25_1_all",
            "Alock": "4_25_1_all",
            "AD": "4_25_0_up08",
            "BD": "4_20_1_up08",
        }.items()
    }


def variants():
    return {"0": BASE, **{k: CHOICE[k] for k in UNIQUE}, **extras()}


def extended_focus():
    return {k: switch(v) for k, v in factors().items()} | {
        "new" + k: fixed(v, LIVE) for k, v in factors().items()
    }


EXTRA = HERE / "extended_manifest.json"


def locked():
    verify_inputs()
    return manifest.sha12(manifest.verify(EXTRA))


FINAL = HERE / "carry_manifest.json"


def carry_rules():
    panel = factors()
    return variants() | {
        "AC": panel["4_25_0_up1"],
        "BC": panel["4_20_1_up1"],
        "Dlock": panel["5_25_1_up08"],
    }


def carry_focus():
    return {"keep" + k: switch(r, keep=True) for k, r in factors().items()}


def freeze_checked():
    locked()
    return manifest.sha12(manifest.verify(FINAL))


ROLL = HERE / "rolling_manifest.json"


def rolling_focus(m):
    rules = {k: carry_rules()[k] for k in ("0", "A", "B", "C", "D", "equal", "Dlock")}
    return {
        (t, k): switch(r, t, keep=True) for t in m.days[:-4] if t >= NOV for k, r in rules.items()
    }


def verify_all():
    freeze_checked()
    return manifest.sha12(manifest.verify(ROLL))
