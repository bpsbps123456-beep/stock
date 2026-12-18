"""Detail of entry/exit price differences vs Yahoo 60m 09:30 open (H2 top-3 held picks)."""
import os, sys
import pandas as pd
WIDE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
idx = list(pd.read_parquet(os.path.join(WIDE, "results/main/daily_U51_K3.parquet")).index.astype(str))
nxt = {idx[i]: idx[i+1] for i in range(len(idx)-1)}
nxt[idx[-1]] = "2026-12-18"
for u in sys.argv[1:]:
    p = pd.read_csv(os.path.join(WIDE, f"results/main/picks_{u}.csv"))
    p = p[(p["rank"] <= 3) & (p["held"] == True) & (p.entry_date >= "2026-07-01") & (p.entry_date <= "2026-12-17")]
    for tk, g in p.groupby("ticker"):
        y = pd.read_parquet(os.path.join(WIDE, "..", "cache", "yf60m_wide", f"{tk}.parquet"))
        y.index = pd.to_datetime(y.index)
        for _, r in g.iterrows():
            for which, d, px in [("entry", r.entry_date, r.entry_px), ("exit", nxt[r.entry_date], r.exit_px)]:
                day = y[y.index.strftime("%Y-%m-%d") == d]
                b = day[(day.index.hour == 9) & (day.index.minute == 30)]
                o = b["Open"].iloc[0] if len(b) else None
                v = b["Volume"].iloc[0] if len(b) else None
                if o is None or abs(o/px-1) > 1e-6:
                    first = day[day.Volume > 0]
                    fo = first["Open"].iloc[0] if len(first) else None
                    ft = first.index[0].strftime("%H:%M") if len(first) else None
                    print(u, tk, which, d, "px", round(px,4), "yf0930", None if o is None else round(o,4), "vol", v, "first_traded", ft, None if fo is None else round(fo,4), "fallback", r.exit_fallback)
