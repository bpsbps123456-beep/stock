"""Post hoc stability checks. Additional times are not candidates in the main grid.

The first read of November and December showed 04:05 and 05:00 ET at the top,
while 08:30 was the winner up to the November training cut. Probe their neighbors.
"""

from datetime import datetime, timezone
import json
import time

import pandas as pd

from capture import D, SRC, TMP, book, save, manifest

NEAR = ("0401", "0404", "0406", "0410", "0455", "0459", "0501", "0505", "0829", "0831")
LOCK2 = D / "neighbor_manifest.json"


def main():
    if LOCK2.exists():
        print(manifest.sha12(manifest.verify(LOCK2)))
        return
    manifest.verify(SRC / "flow23/inputs_manifest.json")
    data = pd.read_csv(SRC / "input.csv")
    a = data[(data.e >= "2026-11") & (data["rank"] == 1)]
    assert len(a) == 37
    TMP.mkdir(exist_ok=True)
    rows = []
    for r in a.itertuples():
        for c in NEAR:
            f = TMP / f"near_{r.e}_{c}.json"
            if not f.exists():
                time.sleep(2.35)
                f.write_text(json.dumps(book(r.e, c, [r.ticker])[0]), encoding="utf8")
            rows.append(json.loads(f.read_text(encoding="utf8")))
        if len(rows) % 50 == 0:
            print(r.e, len(rows), flush=True)
    cols = ["e", "clock", "ticker", "feed"] + [
        k + n for n in ("1", "2") for k in ("time", "bid", "ask", "bs", "as")
    ]
    save("neighbors.csv", rows, cols)
    print(
        manifest.sha12(
            manifest.write(
                LOCK2,
                [D / "neighbors.csv", SRC / "input.csv"],
                provider="Alpaca SIP extra pre-market snapshots around 04:05, 05:00 and 08:30 ET",
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
        )
    )


if __name__ == "__main__":
    main()
