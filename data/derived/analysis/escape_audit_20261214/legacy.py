"""Reproduce old headline claims from their own archives. Keep them separate from new results."""
import json

import numpy as np
import pandas as pd

from signals import after
from sources import HERE, OLD, RESULT, manifest

PRIOR = HERE.parent / "exit_broad_20261123"
CACHE = OLD.parent.parent / "cache"
LOCK = HERE / "legacy_manifest.json"


def freeze():
    oldbars = sorted((PRIOR / "cache/10m").glob("*.parquet"))
    assert len(oldbars) == 129
    prices = [CACHE / name for name in ("broad_daily.parquet", "lev_daily.parquet")]
    if not LOCK.exists():
        manifest.write(LOCK, oldbars + prices, provider="Earlier Alpaca SIP 10Min and yfinance OHLC archives")
    key = manifest.sha12(manifest.verify(LOCK))
    assert len(json.loads(LOCK.read_text(encoding="utf8"))["files"]) == 131
    return oldbars, prices, key


def original_daily(files):
    before = pd.read_csv(OLD, encoding="utf-8-sig")
    ref = before[(before.win == "2026 전체") & before.cost.eq(0)].set_index("sym")
    frames = [pd.read_parquet(p) for p in files]
    history = pd.concat([d[d.index >= "2025-01-01"] for d in frames], axis=0)
    result = []
    for sym, frame in history.groupby("sym"):
        if sym not in ref.index:
            continue
        f = frame.sort_index().dropna(subset=["Open","Close"])
        pos = after(f.Close)[0].shift().loc["2026-01-02":"2026-12-08"].to_numpy()
        data = f.loc["2026-01-02":"2026-12-08"]
        price = np.r_[data.Open, data.Close.iloc[-1]]
        gaps = price[1:] / price[:-1] - 1
        equity = np.r_[1., np.cumprod(1 + gaps * pos)]
        r = ref.loc[sym]
        result.append({"sym":sym, "return_delta":equity[-1]-1-r.rule,
                       "buy_hold_delta":price[-1]/price[0]-1-r.hold,
                       "dd_delta":min(equity/np.maximum.accumulate(equity)-1)-r.mdd_rule,
                       "switch_delta":int(abs(np.diff(pos)).sum())-r.switches})
    values = pd.DataFrame(result)
    assert len(values) == 172
    return values


def original_warning(files):
    parts = []
    for path in files:
        b = pd.read_parquet(path).sort_index()
        mins = b.index.hour * 60 + b.index.minute
        b = b[(mins >= 570) & (mins < 960)].copy()  # original historical mask, before the shortened-day fix
        b["day"] = b.index.tz_localize(None).normalize()
        m = b.index.hour * 60 + b.index.minute
        bars = b.Close.groupby([b.day, (m-570)//40]).last()
        line = bars.ewm(span=100, adjust=False).mean().groupby(level=0).last()
        p = b.groupby("day").agg(close=("Close","last"), low=("Low","min"))
        p["sym"] = path.stem
        state, lo, _ = after(p.close)
        p["held"] = state.shift()
        p["touch"] = p.low <= line.shift()
        p["enabled"] = line.shift() > lo.shift()
        p["same"] = p.close < lo
        p["incl"] = p.same.rolling(5).max().shift(-4)
        p["later"] = p.same.rolling(5).max().shift(-5)
        parts.append(p.loc["2026-01-02":].loc[lambda d: d.held.eq(1) & d.later.notna()])
    z = pd.concat(parts)
    out = []
    for key, mask in [("original",z.held.eq(1)), ("enabled", z.enabled),
                      ("survive",~z.same), ("enabled_survive",z.enabled & ~z.same)]:
        for flag, g in z[mask].groupby("touch"):
            out.append(dict(cohort=key, warn=flag, days=len(g), tickers=g.sym.nunique(),
                            same_count=g.same.sum(), same=g.same.mean(), including_today=g.incl.mean(),
                            next_five=g.later.mean()))
    stats = pd.DataFrame(out)
    a = stats[stats.cohort.eq("original")].set_index("warn")
    ref = json.loads((PRIOR / "results/broad.json").read_text(encoding="utf8"))["warn"]["전체"]
    assert int(a.at[True,"days"]) == ref["경고일"] and a.days.sum() == ref["보유일"]
    for flag, label in [(True,"경고"), (False,"없음")]:
        assert round(a.at[flag,"including_today"]*100,1) == ref[f"5거래일 안 대피({label})%"]
    return stats


def main():
    bars, prices, key = freeze()
    print("archive",key,flush=True)
    daily = original_daily(prices)
    print(daily.iloc[:,1:].abs().max().to_string(),flush=True)
    warn = original_warning(bars)
    print(warn.round(5).to_string(index=False),flush=True)
    RESULT.mkdir(exist_ok=True)
    daily.to_csv(RESULT/"legacy_daily.csv", index=False, float_format="%.12g", lineterminator="\n")
    warn.to_csv(RESULT/"legacy_warning.csv", index=False, float_format="%.12g", lineterminator="\n")


if __name__ == "__main__":
    main()
