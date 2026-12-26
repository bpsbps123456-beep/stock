"""Construct dated signals. Only prior completed bars enter the ranks."""

from source import daily, pd, TMP, ROOT, HERE, OLD, START, END, d, sip, datetime
import requests
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from desk import daily_settlement as settle
from time import sleep


def inputs():
    daily()
    x = pd.read_csv(TMP / "raw.csv")
    y = pd.read_csv(TMP / "split.csv")
    data = x.merge(y, on=["date", "symbol"], suffixes=("", "_s"), validate="one_to_one")
    days = sorted(data.date.unique())
    days = [x for x in days if x <= END]
    hist = {}
    for r in data.itertuples():
        hist[r.date, r.symbol] = (r.close_s, r.volume_s, r.close * r.volume, r.close)
    spins = pd.read_csv(OLD / "actions.csv").query("event=='spinoff'")
    soxx = data.query("symbol=='SOXX'").set_index("date").close_s.reindex(days)
    off = (soxx < soxx.rolling(100).mean()).shift()
    fx = pd.read_csv(ROOT / "data/derived/desk/prices_close.csv", index_col=0)["KRW=X"]
    old = pd.read_csv(OLD / "market.csv", index_col=0)
    fx = old.fx.combine_first(fx)
    sessions = pd.DataFrame(dict(off=off, fx=fx.reindex(days), soxx=soxx), index=days).loc[
        "2026-06-30":
    ]
    print(
        "different vs old",
        sessions.loc[START:"2026-12-11"].off.compare(old.loc[START:].off),
        flush=True,
    )
    assert not sessions.isna().any().any()
    rows = []
    for i, day in enumerate(days):
        if day < START or not off[day]:
            continue
        signal = days[i - 1]
        roster = d.members(signal)
        panel = {}
        for k, r in roster.items():
            values = [
                hist.get((s, r["raw"] if s < r["rename_date"] else k)) for s in days[i - 64 : i]
            ]
            if None not in values:
                panel[k] = values
        for r in spins.itertuples():
            if days[i - 64] < r.day <= signal and r.ticker in panel:
                panel[r.ticker] = [
                    (c / r.factor if t < r.day else c, v, a, b)
                    for t, (c, v, a, b) in zip(days[i - 64 : i], panel[r.ticker])
                ]
        assert len(panel) >= len(roster) * 0.98, (day, len(panel))
        ranked = d.rank_panel(roster, panel)
        for k, b in list(ranked.items())[:40]:
            v = panel[k]
            rows.append(
                dict(
                    day=day,
                    cik=roster[k]["cik"],
                    **b,
                    r1=v[-1][0] / v[-2][0] - 1,
                    r5=v[-1][0] / v[-6][0] - 1,
                    r20=v[-1][0] / v[-21][0] - 1,
                )
            )
    ranks = pd.DataFrame(rows)
    tape = []
    attack = pd.read_csv(OLD / "attack.csv")
    for t, g in data[data.date >= START].groupby("date"):
        prev = days[days.index(t) - 1]
        ids = (
            set(ranks.loc[ranks.day.isin([t, prev]), "ticker"])
            | set(attack.ticker)
            | {"QQQ", "SPY", "SOXX"}
        )
        aliases = {v["raw"]: k for k, v in d.members(prev).items() if t < v["rename_date"]}
        for r in g.itertuples():
            k = aliases.get(r.symbol, r.symbol)
            if k in ids:
                tape.append((t, k, r.open_s, r.close_s, r.close_s / r.close))
    book = pd.DataFrame(tape, columns=["day", "ticker", "o", "c", "factor"])
    print(sessions.off.sum(), len(ranks), flush=True)
    for df, key in [
        (sessions.rename_axis("day").reset_index(), "sessions"),
        (book, "prices"),
        (ranks, "ranks"),
    ]:
        df.to_csv(TMP / (key + ".csv"), index=False)


def high(pair):
    day, group = pair
    f = TMP / ("minute" + day + ".csv")
    if f.exists():
        return pd.read_csv(f)
    start, end = settle.window(day)
    start -= timedelta(minutes=15)
    key, secret = sip._alpaca_credentials()
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    names = {
        ("PSKY" if k == "SKYD" and day < "2026-10-06" else k.replace("-", ".")): k
        for k in group.ticker
    }
    params = dict(
        symbols=",".join(names),
        feed="sip",
        timeframe="1Min",
        asof="-",
        adjustment="raw",
        start=start.isoformat(),
        end=(end - timedelta(seconds=1)).isoformat(),
        limit=10000,
    )
    series = {k: [] for k in names.values()}
    while True:
        for attempt in range(5):
            try:
                resp = requests.get(sip.ALPACA_BARS_URL, headers=headers, params=params, timeout=40)
                resp.raise_for_status()
                page = resp.json()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                sleep(2**attempt)
        for sym, bars in (page.get("bars") or {}).items():
            for b in bars:
                t = datetime.fromisoformat(b["t"].replace("Z", "+00:00"))
                if start <= t < end and b["v"] > 0:
                    series[names[sym]].append(
                        (int((t - start).total_seconds() / 60), b["o"], b["h"], b["l"], b["c"])
                    )
        if not page.get("next_page_token"):
            break
        params["page_token"] = page["next_page_token"]
    rows = []
    for k, bars in series.items():
        if not bars:
            assert k == "KVUE" and day == "2026-11-02", (day, k)
            continue
        row = dict(day=day, ticker=k, last=bars[-1][0], count=len(bars))
        for m in (5, 15, 25):
            window = [v for v in bars if v[0] >= m]
            row["high" + str(m)] = max(v[2] for v in window)
            row["at" + str(m)], row["px" + str(m)] = window[0][:2]
        rows.append(row)
    pd.DataFrame(rows).to_csv(f, index=False)
    return pd.read_csv(f)


def build():
    if (HERE / "inputs_manifest.json").exists():
        raise RuntimeError("Sealed results")
    inputs()
    ranks = pd.read_csv(TMP / "ranks.csv")
    prices = pd.read_csv(TMP / "prices.csv")
    scope = prices.loc[prices.day.isin(ranks.day.unique())]
    with ThreadPoolExecutor(3) as pool:
        frames = list(pool.map(high, scope.groupby("day")))
    bars = pd.concat(frames)
    assert len(bars) == len(scope)
    for key in ["sessions", "prices", "ranks"]:
        pd.read_csv(TMP / (key + ".csv"), float_precision="round_trip").to_csv(
            HERE / (key + ".csv"), index=False, lineterminator="\n"
        )
    bars.to_csv(HERE / "highs.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    build()
