"""(h) A3 shortlist configs (incl. stop/maxhold): CONF/Q mean net per trade with and without the SNDK trade that spans
the 2026-10-28/10-29 minute-data stitch. Exclusion is a rough bound, not a split-fixed rerun."""
import json
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
t = pd.read_parquet(os.path.join(BASE, "results/ema40/trades_shortlist.parquet"))
ef = pd.DatetimeIndex(t.entry_fill).tz_convert("America/New_York")
xf = pd.DatetimeIndex(t.exit_fill).tz_convert("America/New_York")
b = pd.Timestamp("2026-10-29", tz="America/New_York")
span = (t.symbol == "SNDK") & (ef < b) & (xf >= b)
d = ef.strftime("%Y-%m-%d")
conf = (d >= "2026-09-01") & (d <= "2026-12-07")
q = (d >= "2026-09-08") & (d <= "2026-12-07")
rows = []
for c, g in t.groupby("config_id"):
    k = g.index
    rows.append({"config": c, "n_CONF": int(conf[k].sum()), "CONF": round(t.net[k][conf[k]].mean() * 100, 3),
                 "CONF_excl_span": round(t.net[k][conf[k] & ~span[k]].mean() * 100, 3),
                 "Q": round(t.net[k][q[k]].mean() * 100, 3), "Q_excl_span": round(t.net[k][q[k] & ~span[k]].mean() * 100, 3),
                 "span": int(span[k].sum())})
json.dump({"note": "A3 shortlist configs: CONF/Q mean net per trade (%) with and without the SNDK trade spanning the "
                   "10-28/10-29 stitch (exclusion = rough bound, not a split-fixed rerun; stop configs included)",
           "rows": rows},
          open(os.path.join(BASE, "results/verify/task_h_shortlist_excl_span.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(len(rows))
