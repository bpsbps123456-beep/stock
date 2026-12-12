"""Collect a temporary SIP panel. Locked study runs only read the packaged inputs."""
from datetime import datetime
import os
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from desk.defensive_screener import fetch_sip_bars

TEMP = Path(os.environ.get("TEMP", "/tmp")) / "gbrc_defense_h2_20261212"
SOURCE = HERE.parent / "finviz_smallcap_20261208/results/build/inputs_monthly.csv"
OLD = HERE.parent / "finviz_rotation_20261119"
PREV = HERE.parent / "desk_recheck_20261212"
FIRST = "2026-01-02"
LAST = "2026-12-11"
REF = ["SPY", "QQQ", "SOXX", "RSP", "USMV", "SPLV"]
EXTRA = ["QXO", "SAN", "PSA", "KMB", "HZN", "VMRK", "VIA", "CGON", "KYMR", "INSM", "MRNA", "RIG"]
EXTRA += ["SKY", "ARM", "SAP", "MELI", "MSTR", "SNOW"]
NAMES = {"BNY": ("BK", "2026-05-21"), "ECHO": ("SATS", "2026-06-24"),
         "MRSH": ("MMC", "2026-01-14")}


def constituents():
    df = pd.read_csv(SOURCE, low_memory=False)
    table = df[(df.month == "2026-07") & (df.source != "smallcap")].copy()
    table = table.sort_values("symbol").set_index("symbol")
    assert len(table) == table.index.nunique() == 897
    return table[["raw", "cik", "sector", "source"]]


def collect():
    if (HERE / "inputs_manifest.json").exists():
        raise RuntimeError("Use study.py to replay frozen inputs")
    TEMP.mkdir(exist_ok=True)
    rows = constituents()
    # Include old symbols as well. Coverage and successor mappings are checked separately.
    others = pd.read_csv(PREV / "screen.csv").symbol
    symbols = sorted(set(rows.index) | set(rows.raw) | set(REF) | set(EXTRA) | set(others))
    end = datetime.fromisoformat("2026-12-11T18:00:00-05:00")
    for field in ("split", "raw", "split,spin-off"):
        dest = TEMP / f"{field}.csv"
        old = [s for s, _ in NAMES.values()]
        current = pd.read_csv(dest) if dest.exists() else pd.DataFrame()
        need = sorted(set(symbols + old) - (set(current.ticker) if not current.empty else set()))
        if not need:
            continue
        panel = fetch_sip_bars(need, FIRST, LAST, end, adjustment=field, batch_size=38, workers=4)
        bars = [(d, tk, *row) for tk in sorted(panel) for d, row in sorted(panel[tk].items())]
        df = pd.DataFrame(bars, columns=["day", "ticker", "open", "close", "volume"])
        df = pd.concat([current, df], ignore_index=True).sort_values(["ticker", "day"])
        df.to_csv(dest, index=False)
        print(field, len(symbols), len(df), sorted(set(symbols)-set(df.ticker)), flush=True)


def frame(name):
    return pd.read_csv(TEMP / f"{name}.csv").set_index(["ticker", "day"]).sort_index()


def factors(raw, split, adjusted, tickers):
    """Use constant factors for each split, never round pre-event daily returns."""
    from fractions import Fraction
    import numpy as np
    events = []
    for kind, mult in [("split", raw.close / split.close), ("spinoff", split.close / adjusted.close)]:
        for symbol, group in mult[(mult - 1).abs() > .002].groupby(level=0):
            if symbol not in tickers:
                continue
            assert group.max() / group.min() < 1.002
            size = float(group.median())
            if kind == "split":
                size = float(Fraction(size).limit_denominator(25))
            dates = raw.loc[symbol].index
            assert len(group) < len(dates)
            events.append((symbol, dates[len(group)], kind, size))
    missing = raw.index.difference(adjusted.index).to_frame(index=False)
    if len(missing):
        assert set(missing.ticker) == {"IP"} and missing.day.max() == "2026-12-04"
        # IP distributed 0.36 SMDS per share. Convert the ADS value to IP at the opening auction.
        first = "2026-12-07"
        smds = fetch_sip_bars(["SMDS"], first, first, datetime.fromisoformat(
            "2026-12-11T18:00:00-05:00"), adjustment="raw")["SMDS"][first][0]
        events.append(("IP", first, "spinoff", 1 + .36*smds/raw.at[("IP", first), "open"]))
    assert np.isfinite([event[-1] for event in events]).all()
    return pd.DataFrame(events, columns=["ticker", "day", "event", "factor"])


def package():
    if (HERE / "inputs_manifest.json").exists():
        raise RuntimeError("Inputs are locked")
    import numpy as np
    sys.path.insert(0, str(PREV))
    import study
    roster = constituents()
    lookup = dict(NAMES)
    raw = frame("raw")
    for tk, row in roster.iterrows():
        if tk != row.raw:
            lookup[tk] = (row.raw, raw.loc[tk].index.min())
    for tk, (old, boundary) in lookup.items():
        assert raw.loc[old].index[raw.loc[old].index < boundary].max() < boundary
        roster.at[tk, "raw"] = old
        roster.at[tk, "rename_date"] = boundary
    roster.to_csv(HERE / "stocks.csv", lineterminator="\n")
    cols = sorted((set(raw.index.get_level_values(0)) - {x[0] for x in lookup.values()}) | set(roster.index))
    events = factors(raw, frame("split"), frame("split,spin-off"), cols)
    events.to_csv(HERE / "actions.csv", index=False, lineterminator="\n")
    for field in ["open", "close", "volume"]:
        panel = raw[field].unstack(0)
        for new, (old, boundary) in lookup.items():
            panel.loc[panel.index < boundary, new] = panel[old]
        panel = panel.reindex(columns=cols)
        assert len(panel) == 238 and panel.index[-1] == LAST
        panel.to_csv(HERE / f"{field}.csv", float_format="%.12g", lineterminator="\n")
    # Freeze dated SOXX switches and TIME positions from the earlier certified replay.
    books, _ = study.books(study.inputs())
    r = study.Replay(books, study.screens())
    assert (r.days == panel.index).all()
    desk = pd.DataFrame({"fx": r.book.fx[r.k:], "off": ~r.lines[100]}, index=r.days)
    desk.index.name = "day"
    desk.to_csv(HERE / "market.csv", lineterminator="\n")
    plan = r.plan("TIME", 100, "cash")
    frozen = []
    for i, w in plan.items():
        if r.days[i] >= "2026-06-29" and w:
            frozen.extend((r.days[i], tk, wt) for tk, wt in sorted(w.items()))
    assert frozen[0][0] == "2026-06-29"
    pd.DataFrame(frozen, columns=["day", "ticker", "weight"]).to_csv(
        HERE / "attack.csv", index=False, lineterminator="\n")
    # Auxiliary baseline reconstructed with the same large/mid research universe in December.
    prior = pd.read_csv(SOURCE, low_memory=False)
    shadow = prior[(prior.month >= "2026-07") & prior.symbol.isin(roster.index)
                   & prior.pass_S0_tight].sort_values(["relvol", "symbol"], ascending=[False, True])
    baskets = []
    for recipe in ["20s", "30l"]:
        for month, names in r.baskets[recipe].items():
            if month >= "2026-07":
                baskets.extend((month, recipe, t) for t in names)
    for month, group in shadow.groupby("month"):
        baskets.extend((month, "match", t) for t in group.symbol.head(7))
    pd.DataFrame(baskets, columns=["month", "kind", "ticker"]).to_csv(
        HERE / "baseline.csv", index=False, lineterminator="\n")
    print("history", len(cols), len(events), desk.loc["2026-07":].off.sum())
    assert np.isfinite(desk.fx).all()
    proof()


def proof():
    """Keep frozen price comparisons and corporate actions independent of upstream edits."""
    import json
    from gbrc import manifest
    original = [OLD / k / "technical_inputs/terminal_events.csv" for k in ("", "midcaps")]
    events = pd.concat([pd.read_csv(p).rename(columns={"delivered": "successor"})
                        for p in original], ignore_index=True)
    events.loc[events.from_date >= "2026-07"].to_csv(
        HERE / "prior_events.csv", index=False, lineterminator="\n")
    ret = pd.read_csv(PREV / "returns.csv", index_col=0).filter(
        items=["TIME_100_20s", "TIME_100_30l", "TIME_100_cash"]).loc["2026-07":]
    nov = pd.read_csv(PREV / "november.csv", index_col=0)
    ret["nov_nav"] = nov.TIME_100_20s
    ret["keep_nav"] = nov.keep_20s
    ret["ledger"] = nov.ledger
    ret.to_csv(HERE / "control_check.csv", index_label="day", lineterminator="\n")
    refs = original + [SOURCE, OLD / "broad_sources.json", OLD / "midcaps/membership_source.json",
                       PREV / "inputs_manifest.json", PREV / "returns.csv", PREV / "november.csv",
                       PREV / "study.py", ROOT / "desk/defensive_screener.py"]
    details = manifest.build(refs, provider="Extraction lineage (replay uses packaged observations only)")
    details["large"] = json.loads(refs[3].read_text(encoding="utf-8"))[6]
    details["mid"] = json.loads(refs[4].read_text(encoding="utf-8"))
    assert details["large"]["month"] == "2026-07"
    (HERE / "sources.json").write_text(json.dumps(details, ensure_ascii=False, indent=1)+"\n",
                                      encoding="utf-8", newline="\n")


if __name__ == "__main__":
    collect()
    package()
