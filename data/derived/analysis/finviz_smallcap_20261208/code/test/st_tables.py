"""Small-cap pass/selection counts and liquidity of selected small caps (reads results/test/baskets.csv).

py -X utf8 data/derived/analysis/finviz_smallcap_20261208/code/test/st_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2] / "results" / "test"
b = pd.read_csv(R / "baskets.csv")
d = pd.read_csv(Path(__file__).resolve().parents[2] / "results/build/inputs_monthly.csv",
                usecols=["signal_date", "symbol", "dollar_volume_20d", "cap_usd", "source"])
d = d.set_index(["signal_date", "symbol"])
out = {}
for v, g in b.groupby("variant", sort=False):
    names = [(r.signal, s) for r in g.itertuples() for s in (r.held_smallcap_names.split("|") if isinstance(r.held_smallcap_names, str) else [])]
    dv = [d.at[k, "dollar_volume_20d"] for k in names]
    caps = [d.at[k, "cap_usd"] for k in names]
    out[v] = {"passed_smallcap_roster_by_month": g.passed_smallcap_roster.tolist(),
              "held_smallcap_roster_by_month": g.held_smallcap_roster.tolist(),
              "held_cap_le_2b_by_month": g.held_cap_le_2b.tolist(),
              "held_total_by_month": g.held.tolist(),
              "smallcap_slots_total": int(len(names)), "slots_total": int(g.held.sum()),
              "median_dollar_volume_20d_selected_smallcaps": float(np.median(dv)) if dv else None,
              "min_dollar_volume_20d_selected_smallcaps": float(np.min(dv)) if dv else None,
              "median_cap_selected_smallcaps": float(np.median(caps)) if caps else None}
# months where the expanded S0 differs from the live S0 (held names)
s0 = b[b.variant.eq("S0")].set_index("signal").held_names.fillna("")
s0l = b[b.variant.eq("S0L")].set_index("signal").held_names.fillna("")
s0o = b[b.variant.eq("S0o")].set_index("signal").held_names.fillna("")
s0lo = b[b.variant.eq("S0Lo")].set_index("signal").held_names.fillna("")
out["_S0_vs_S0L_months_different_held"] = int((s0 != s0l).sum())
out["_S0o_vs_S0Lo_months_different_held"] = int((s0o != s0lo).sum())
(R / "smallcap_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for k, v in out.items():
    print(k, v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()})
# merge into summary.json (run after st_run.py and st_lookahead.py)
s = json.loads((R / "summary.json").read_text(encoding="utf-8"))
s["smallcap_stats"] = out
s["lookahead"] = json.loads((R / "lookahead.json").read_text(encoding="utf-8"))
sel = s["selection"]["tight"]
bars = {(x["variant"], x["comparator"]): x for x in s["bars"]}
s["verdict"] = {
    "adopted_variants": [f"{v}/{c}" for (v, c), x in bars.items() if x["adopt"]],
    "pre_declared_selection_tight": sel["picked"],
    "pre_declared_selection_tight_bars": {k: bars[(sel["picked"], "production_S0L")][k] for k in ("pass_a", "pass_b", "pass_c", "adopt")},
    "decision": "reject (no variant clears all of a, b, c)" if not any(x["adopt"] for x in bars.values()) else "see adopted_variants",
}
(R / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(s["verdict"])
