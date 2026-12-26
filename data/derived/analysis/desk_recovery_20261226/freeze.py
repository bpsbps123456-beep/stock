"""Freeze small input extracts. Do not modify the paper account or use the personal journal."""

from source import HERE, ROOT, OLD, TMP, END, pd
from gbrc import manifest
import json

LOCK = HERE / "inputs_manifest.json"


def freeze():
    if LOCK.exists():
        return manifest.verify(LOCK)
    raw = pd.read_csv(TMP / "split.csv")
    a = pd.read_csv(OLD / "attack.csv")
    start = raw[raw.symbol.isin(a.ticker) & raw.date.isin(["2026-06-29", "2026-06-30"])]
    start.to_csv(HERE / "seed.csv", index=False, lineterminator="\n")
    nav = pd.read_json(ROOT / "data/derived/desk/sim_account_nav.jsonl", lines=True)
    nav = nav[nav.date <= END].copy()
    for k in ["nav_krw", "nav_usd"]:
        nav[k] = nav[k] / nav[k].iloc[0]
    nav[["date", "nav_krw", "nav_usd", "reconstructed"]].to_csv(
        HERE / "account.csv", index=False, lineterminator="\n"
    )
    saved = []
    base = ROOT / "data/normalized/desk_daily"
    for f in sorted(base.glob("2026-12-*.json")):
        if f.stem > END:
            continue
        signal = json.loads(f.read_text(encoding="utf8"))
        fill = json.loads((base / "fills" / f.name).read_text(encoding="utf8"))
        assert (
            signal["sha256"] == fill["signal"]
            and not signal["late"]
            and signal["signal_date"] < f.stem
        )
        for r in signal["names"]:
            saved.append(
                (
                    f.stem,
                    r["ticker"],
                    r["weight"],
                    r["volatility"],
                    fill["bars"][r["ticker"]]["high"],
                )
            )
    assert len(saved) == 45
    pd.DataFrame(saved, columns=["day", "ticker", "weight", "volatility", "high"]).to_csv(
        HERE / "saved.csv", index=False, lineterminator="\n"
    )
    files = [
        HERE / x
        for x in "sessions.csv prices.csv ranks.csv highs.csv seed.csv account.csv saved.csv BRIEF.md".split()
    ]
    files += [
        OLD / x for x in "attack.csv actions.csv terminals.csv prior_events.csv stocks.csv".split()
    ]
    files += [
        ROOT / "gbrc/overfit.py",
        ROOT / "desk/daily_defense.py",
        HERE.parent / "desk_profit_20261214/grid_open.csv",
    ]
    assert all(f.is_file() for f in files)
    return manifest.write(
        LOCK,
        files,
        provider="Alpaca SIP raw and split daily, regular minute aggregates, desk FX, frozen paper NAV ratios, June roster and attack targets",
    )


if __name__ == "__main__":
    print(manifest.sha12(freeze()))
