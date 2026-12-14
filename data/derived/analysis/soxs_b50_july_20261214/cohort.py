"""Use the two pinned B50 studies without changing either study's registry or source data."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tempfile
import sys
import shutil

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "soxs_b50_exits_20261214"))
from exits import Experiment, Rule, Stop, RULE, ROOT, HERE as EXITS
from focus import FINE
from verification import DOWN, freeze, study
from gbrc import manifest

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
EXEC = HERE.parent / "soxs_execution_20261212"
FIXED = tuple(Rule("fixed", Stop(p)) for p in FINE)
SPEC = {r.name: r for r in (*FIXED, *RULE.values())}
STOPS = tuple(dict.fromkeys(r.stop for r in SPEC.values()))
FOCUS = (
    "F0",
    "F6",
    "F7p8",
    "F8",
    "F8p1",
    "F10",
    "F12",
    "T8a180",
    "T8a60",
    "T12b30",
    "R0x1",
    "R25x1",
    "R25x5",
    "R150x15",
    "R0x1_F8",
    "R25x5_F8",
    "R0x1_T8a60",
    "R25x5_T6a360",
    "T12b720",
    "T6b180",
    "T12a720",
    "R200x15_F8",
)
assert len(SPEC) == 993 and len(STOPS) == 237 and set(FOCUS) <= SPEC.keys()


class Combined(Experiment):
    def candidates(self, mode, code):
        if code in RULE:
            return super().candidates(mode, code)
        if (mode, code) not in self.pool:
            self.candidates(mode, "F0")
            self.pool[mode, code] = {
                key: p.resolve(SPEC[code]) for key, p in self.positions[mode].items()
            }
        return self.pool[mode, code]


def table(folder, name):
    return pd.read_csv(folder / "results" / (name + ".csv"), float_precision="round_trip")


def pin(source):
    """The old study verifies the bar files as well. Include them directly in this listing."""
    listing = HERE / "inputs_manifest.json"
    with tempfile.TemporaryDirectory(prefix="b50_inputs_jul_") as td:
        base = Path(td)
        files = []

        def stage(rel):
            p = ROOT / rel
            if not p.is_file():
                p = source / rel
            dest = base / rel
            dest.parent.mkdir(exist_ok=True, parents=True)
            if p.suffix in (".csv", ".json", ".pine", ".py", ".md"):
                dest.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
            else:
                shutil.copyfile(p, dest)
            files.append(dest)

        import json

        old = json.loads((EXITS / "inputs_manifest.json").read_text("utf8"))
        for item in old["files"]:
            stage(item["path"])
        manifest.verify(EXITS / "inputs_manifest.json", base)
        for folder, names in [
            (EXITS, ("grid", "daily", "validation", "quote_grid", "choices", "rules")),
            (DOWN, ("validation",)),
        ]:
            for name in names:
                stage((folder / "results" / (name + ".csv")).relative_to(ROOT))
        for name in ("inputs_manifest", "cross_manifest"):
            stage((EXITS / (name + ".json")).relative_to(ROOT))
        for name in ("factors", "first"):
            stage("quotes/" + name + ".csv")
        manifest.verify(EXEC / "quotes_manifest.json", base)
        return freeze(
            base,
            files,
            listing,
            "SOXS·SOXX SIP/BOATS 분봉, XNYS, 신호·가격 기준, 진입 호가 및 기존 검산표(LF)",
        )


@contextmanager
def timeline(source):
    source = Path(source).resolve()
    if source.is_relative_to(ROOT) or Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT):
        raise ValueError("원시 시세와 임시 폴더는 작업 공간 밖에 두세요")
    with study(source) as (old, soxx, events, calendar, checks):
        checks = dict(checks, reference=checks["inputs"], inputs=pin(source))
        sim = Combined(old.tape, soxx, old.signals)
        yield sim, events, calendar, checks
