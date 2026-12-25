"""연구 테이프(soxs_flow_20261225/code/engine.py TAPES)에서 바탕 봉 base.parquet을 만든다. 한 번만 쓴다."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "analysis/soxs_flow_20261225/code"))
import engine as E  # noqa: E402

since = pd.Timestamp("2026-08-31 20:00", tz="America/New_York").value
rows = []
for s, m in E.TAPES.items():
    d = pd.DataFrame({k: getattr(m, k) for k in "tohlcv"} | {"ok": m.ok})
    rows.append(d[d.t >= since].assign(symbol=s))
d = pd.concat(rows, ignore_index=True).astype({k: "float64" for k in "ohlcv"} | {"t": "int64", "ok": bool})
out = HERE / (sys.argv[1] if len(sys.argv) > 1 else "base.parquet")
d.to_parquet(out, index=False, compression="zstd")
assert pd.read_parquet(out).equals(d)
print(out.name, len(d), d.groupby("symbol").agg(n=("t", "size"), blocked=("ok", lambda x: int((~x).sum()))).to_dict())
