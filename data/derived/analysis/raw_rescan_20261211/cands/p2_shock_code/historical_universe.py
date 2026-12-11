
"""Recover the original 137-symbol hybrid universe from the October 7 watchlist."""
import json
import subprocess
import sys
from types import ModuleType

from download import ANALYSIS, ROOT, CANDS, TREND

sys.path.insert(0, str(ANALYSIS / "dip_reason" / "code"))
import fetch

if __name__ == "__main__":
    historical = ModuleType("historical_watchlist")
    historical.__file__ = str(ROOT / "watchlist.py")
    source = subprocess.check_output(["git", "show", "9fc4fa05:watchlist.py"], cwd=ROOT)
    exec(compile(source, historical.__file__, "exec"), historical.__dict__)
    fetch.w = historical
    universe = sorted(set(fetch.universe()) | set(fetch.user_universe()["합집합"]))
    print(len(universe), "symbols, original Yahoo 3m cache lacks",
          sorted(set(universe) - {p.stem[3:] for p in TREND.glob("1m_*.parquet")}))
    if len(universe) != 137:
        raise RuntimeError("Expected the original 137 symbols")
    (CANDS / "p2_shock_code" / "historical_137.json").write_text(
        json.dumps(universe, indent=1) + "\n", encoding="utf-8")
