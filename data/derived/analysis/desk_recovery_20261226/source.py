"""Rebuild the research inputs with the desk's read-only SIP feed."""

from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from desk import daily_defense as d, defensive_screener as sip  # noqa: E402

TMP = Path(tempfile.gettempdir()) / "desk_dec26_sip32"
TMP.mkdir(exist_ok=True)
START, END = "2026-07-01", "2026-12-24"
OLD = d.UNIVERSE


def daily():
    stocks = d.members("2026-06-30")
    a = pd.read_csv(OLD / "attack.csv")
    names = sorted(
        set(stocks) | {r["raw"] for r in stocks.values()} | set(a.ticker) | {"SOXX", "QQQ", "SPY"}
    )
    for tag in ["raw", "split"]:
        path = TMP / (tag + ".csv")
        if path.exists():
            continue
        bars = sip.fetch_sip_bars(
            names,
            "2026-02-02",
            END,
            datetime.now(timezone.utc),
            adjustment=tag,
            batch_size=40,
            workers=3,
        )
        df = pd.DataFrame(
            [(k, t, *v) for k, x in bars.items() for t, v in x.items()],
            columns=["symbol", "date", "open", "close", "volume"],
        )
        print(tag, len(df), df.date.max(), set(names) - set(df.symbol), flush=True)
        assert df.date.max() == END and len(df) > 105000
        df.sort_values(["date", "symbol"]).to_csv(path, index=False)


if __name__ == "__main__":
    daily()
