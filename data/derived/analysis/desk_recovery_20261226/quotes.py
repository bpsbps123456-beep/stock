"""Read the first valid consolidated quote at fixed delays. No orders."""

from engine32 import Market, Rule, HERE, OLD, pd, manifest, LOCK
from source import TMP
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import sys

sys.path.insert(0, str(OLD))
from intraday_input import Get

QLOCK = HERE / "quote_manifest.json"


def symbols(m):
    names = {t: set() for t in m.rows}
    for n, h in product((4, 5, 6, 7), (10, 15, 20, 25, 30, 35, 40)):
        r = Rule(n=n, keep=h)
        for start in (
            0,
            m.days.index("2026-11-02"),
            m.days.index("2026-12-01"),
            m.days.index("2026-12-14"),
        ):
            held = ()
            for t in m.days[start:]:
                if t not in names:
                    held = ()
                    continue
                names[t].update(held)
                held = m.select(t, r, held)
                names[t].update(held)
    return [(t, sorted(g & m.px[t].keys())) for t, g in names.items()]


def gather():
    if QLOCK.exists():
        return manifest.verify(QLOCK)
    feed = Get()
    m = Market()

    def one(job):
        day, keys = job
        f = TMP / ("quotes" + day + ".csv")
        if f.exists():
            return pd.read_csv(f)
        alias = {
            ("PSKY" if k == "SKYD" and day < "2026-10-06" else k.replace("-", ".")): k for k in keys
        }
        rows = []
        for tick in (1, 5, 15):
            now = pd.Timestamp(day + " 09:30", tz="America/New_York") + pd.Timedelta(minutes=tick)
            need = set(alias)
            for a, b in [(0, 2), (2, 10), (10, 60)]:
                if not need:
                    break
                z = feed.fetch(
                    sorted(need),
                    "quotes",
                    now + pd.Timedelta(seconds=a),
                    now + pd.Timedelta(seconds=b),
                )
                for k, qq in z.items():
                    for q in qq:
                        lag = (pd.Timestamp(q["t"]).value - now.value) / 1e9
                        if 0 <= lag < 60 and 0 < q["bp"] <= q["ap"] and min(q["bs"], q["as"]) > 0:
                            rows.append((day, alias[k], tick, q["bp"], q["ap"], round(lag, 6)))
                            need.remove(k)
                            break
            if need:
                print(day, tick, need, flush=True)
        data = pd.DataFrame(rows, columns=["day", "ticker", "minute", "bid", "ask", "lag"])
        data.to_csv(f, index=False)
        return data

    with ThreadPoolExecutor(4) as pool:
        z = pd.concat(list(pool.map(one, symbols(m))))
    print(len(z), feed.count)
    z.sort_values(["day", "minute", "ticker"]).to_csv(
        HERE / "quotes.csv", index=False, lineterminator="\n"
    )
    return manifest.write(
        QLOCK,
        [LOCK, HERE / "quotes.csv", HERE / "BRIEF33.md"],
        provider="SIP first valid BBO at 1, 5 and 15 minutes",
    )


if __name__ == "__main__":
    print(manifest.sha12(gather()))
