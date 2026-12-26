"""Overlay only the paired USD difference on the daily recorded paper account."""

import json
from source import ROOT, HERE, pd
from freeze import LOCK, manifest
from engine32 import Market, BASE
from confirm import CAND
from study import ret, save

FIRST = "2026-12-14"
FILE = HERE / "adoption_manifest.json"


def freeze():
    if FILE.exists():
        return manifest.verify(FILE)
    info = json.loads(
        (ROOT / "data/normalized/desk_finviz/2026-12.json").read_text(encoding="utf8")
    )
    saved = pd.read_csv(HERE / "saved.csv")
    assert set(info["symbols"]).isdisjoint(saved.loc[saved.day == FIRST, "ticker"])
    parts = []
    for field in ("open", "close"):
        df = pd.read_csv(ROOT / f"data/derived/desk/prices_{field}.csv", index_col=0)
        parts.append(df.loc[FIRST:"2026-12-24", sorted(set(saved.ticker))].stack().rename(field))
    pd.concat(parts, axis=1).rename_axis(["day", "ticker"]).to_csv(
        HERE / "desk_marks.csv", lineterminator="\n"
    )
    return manifest.write(
        FILE,
        [LOCK, HERE / "desk_marks.csv", ROOT / "data/normalized/desk_finviz/2026-12.json"],
        provider="Desk open and close marks for the nine completed sessions following adoption",
    )


def run():
    m = Market()
    print(manifest.sha12(freeze()))
    for v in pd.read_csv(HERE / "desk_marks.csv").itertuples():
        if v.ticker in m.px[v.day]:
            p = m.px[v.day][v.ticker]
            assert p.factor == 1
            m.px[v.day][v.ticker] = p._replace(o=v.open, c=v.close)
    nav = pd.read_csv(HERE / "account.csv", index_col=0)
    real = nav[["nav_krw", "nav_usd"]].pct_change().loc[FIRST:]
    for r in [BASE, CAND]:
        b = m.run(r, start=m.days.index(FIRST))
        real[r.key] = b.usd
    real["paired_krw"] = (1 + real.nav_krw) * (1 + real[CAND.key]) / (1 + real[BASE.key]) - 1
    real["mark_gap"] = real.nav_usd - real[BASE.key]
    print(real.round(6).to_string())
    print(ret(real[["nav_krw", "paired_krw"]]))
    save(real, "adoption")


if __name__ == "__main__":
    run()
