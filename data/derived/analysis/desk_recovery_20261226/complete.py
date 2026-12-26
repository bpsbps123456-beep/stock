"""For symbols without a valid quote in minute one, wait for a genuine later print."""

from quotes import HERE, manifest, QLOCK, symbols, Market, Get, pd

FILE = HERE / "completion_manifest.json"


def complete():
    manifest.verify(QLOCK)
    if FILE.exists():
        return manifest.verify(FILE)
    existing = pd.read_csv(HERE / "quotes.csv")
    seen = set(zip(existing.day, existing.ticker, existing.minute))
    feed = Get()
    rows = []
    for t, names in symbols(Market()):
        for k in names:
            for j in (1, 5, 15):
                if (t, k, j) in seen:
                    continue
                now = pd.Timestamp(t + " 09:30", tz="America/New_York") + pd.Timedelta(minutes=j)
                vendor = "PSKY" if k == "SKYD" and t < "2026-10-06" else k.replace("-", ".")
                data = feed.fetch(
                    [vendor],
                    "quotes",
                    now + pd.Timedelta(seconds=60),
                    now + pd.Timedelta(minutes=9),
                )
                for q in data.get(vendor, []):
                    if 0 < q["bp"] <= q["ap"] and min(q["as"], q["bs"]) > 0:
                        lag = (pd.Timestamp(q["t"]).value - now.value) / 1e9
                        rows.append((t, k, j, q["bp"], q["ap"], lag))
                        print(rows[-1])
                        break
                else:
                    raise ValueError((t, k, j))
    pd.DataFrame(rows, columns=existing.columns).to_csv(
        HERE / "late_quotes.csv", index=False, lineterminator="\n"
    )
    return manifest.write(
        FILE,
        [QLOCK, HERE / "late_quotes.csv"],
        provider="SIP delayed first valid quote within nine minutes",
    )


if __name__ == "__main__":
    print(manifest.sha12(complete()))
