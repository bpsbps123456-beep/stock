"""Include sales of weekly holdings at the first quote of a defensive episode."""

from quotes import Get, Market, pd, HERE, manifest, ThreadPoolExecutor
from complete import FILE

TRANS = HERE / "transition_manifest.json"


def run():
    manifest.verify(FILE)
    if TRANS.exists():
        return manifest.verify(TRANS)
    feed = Get()
    m = Market()
    jobs = []
    for i, t in enumerate(m.days):
        if m.off[t] and not m.off[m.days[i - 1]]:
            prev = max(k for k in m.attack if k < t)
            for j in (1, 5, 15):
                jobs.append((t, j, set(m.attack[prev])))

    def one(job):
        t, j, keys = job
        now = pd.Timestamp(t + " 09:30", tz="America/New_York") + pd.Timedelta(minutes=j)
        rows = []
        for a, b in [(0, 1), (1, 5), (5, 30), (30, 120)]:
            if not keys:
                break
            data = feed.fetch(
                sorted(keys), "quotes", now + pd.Timedelta(seconds=a), now + pd.Timedelta(seconds=b)
            )
            for k, series in data.items():
                for q in series:
                    if 0 < q["bp"] <= q["ap"] and min(q["as"], q["bs"]) > 0:
                        rows.append(
                            (
                                t,
                                k,
                                j,
                                q["bp"],
                                q["ap"],
                                (pd.Timestamp(q["t"]).value - now.value) / 1e9,
                            )
                        )
                        keys.remove(k)
                        break
        assert not keys, keys
        return rows

    with ThreadPoolExecutor(4) as pool:
        rows = sum(list(pool.map(one, jobs)), [])
    ref = pd.read_csv(HERE / "quotes.csv")
    known = set(zip(ref.day, ref.ticker, ref.minute))
    data = pd.DataFrame([v for v in rows if v[:3] not in known], columns=ref.columns)
    data.to_csv(HERE / "transition.csv", index=False, lineterminator="\n")
    return manifest.write(
        TRANS,
        [FILE, HERE / "transition.csv", HERE / "exit_manifest.json"],
        provider="SIP sale quotes on entry to defensive regime",
    )


if __name__ == "__main__":
    print(manifest.sha12(run()))
