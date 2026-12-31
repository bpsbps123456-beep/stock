"""직전 분기에 1위였던 업종의 단기 강세가 이어졌는지 관찰한다."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from data.derived.analysis.sector_etf_20261231 import study
from gbrc import manifest

HERE = Path(__file__).resolve().parent


def starts(board, spy5):
    """연속 표시 중 첫날만 쓴다. 신호 입력은 당일 마감까지다."""
    r5 = board["returns"][5]
    rk = board["ranks"]
    lead = board["trails"][20, 3].leader
    fast = (rk[5] <= 3) & (rk[20] > 3) & r5.gt(spy5.clip(lower=0), axis=0)
    new = fast & ~fast.shift(1, fill_value=False)
    last = {}
    for i, j in zip(*np.nonzero(new.to_numpy())):
        key = new.columns[j]
        if i < 60 or pd.isna(lead.iat[i]) or lead.iat[i] == key or i - last.get(key, -5) < 5:
            continue
        last[key] = i
        if new.index[i] < study.START:
            continue
        prev = lead.iloc[i - 60 : i]
        if prev.isna().any():
            raise ValueError("60-session leadership history incomplete")
        dates = prev.index[prev == key]
        yield int(i), key, lead.iat[i], dates[-1] if len(dates) else ""


def events(book, indiv, close):
    ix = close.index
    # 신호 전 5일부터 후 5일까지의 누적 수익률. 전 구간 관측된 ETF만 반영.
    ten = close.pct_change(10, fill_method=None).mul(100).where(close.rolling(11).count().eq(11))
    rows = []
    for panel, board in book.items():
        rk, ret = board["ranks"], board["returns"]
        lead = board["trails"][20, 3].leader
        for i, key, base, prior in starts(board, indiv[5].SPY):
            d = ix[i]
            row = dict(
                panel=panel,
                date=d,
                id=key,
                name=board["names"][key],
                former=bool(prior),
                last_lead=prior,
                leader=base,
                leader_name=board["names"][base],
                r5=ret[5].at[d, key],
                rank5=int(rk[5].at[d, key]),
                r20=ret[20].at[d, key],
                rank20=int(rk[20].at[d, key]),
                leader20=ret[20].at[d, base],
                spy5=indiv[5].at[d, "SPY"],
            )
            if i + 5 < len(ix):
                end = ix[i + 5]
                a, b = ret[5].at[end, key], ret[5].at[end, base]
                whole = ten.loc[end, board["members"][key]].median()
                if not np.isfinite([a, b, whole]).all():
                    raise ValueError((panel, d, key))
                row.update(
                    end5=end,
                    fwd5=a,
                    leader_fwd5=b,
                    spy_fwd5=indiv[5].at[end, "SPY"],
                    diff=a - b,
                    fell_behind=int(a < 0 and a < b),
                    round_trip=whole,
                    gave_back=int(whole <= 0),
                )
            if i + 20 < len(ix):
                nxt = lead.iloc[i + 1 : i + 21]
                hit = nxt.index[nxt.eq(key)]
                row.update(
                    end20=ix[i + 20],
                    led20=int(len(hit) > 0),
                    first_confirm=hit[0] if len(hit) else "",
                )
            rows.append(row)
    return pd.DataFrame(rows)


def summary(rows, start, end):
    signal = rows[rows.date.between(start, end)]
    a = signal[signal.end5.fillna("9999").le(end)]
    b = signal[signal.end20.fillna("9999").le(end)]
    return dict(
        signals=len(signal),
        n5=len(a),
        down=int((a.fwd5 < 0).sum()),
        lagged=int((a["diff"] < 0).sum()),
        fell_behind=int(a.fell_behind.sum()),
        gave_back=int(a.gave_back.sum()),
        avg5=a.fwd5.mean(),
        avg_gap=a["diff"].mean(),
        med_gap=a["diff"].median(),
        n20=len(b),
        led20=int(b.led20.sum()),
    )


def summarize(rows):
    periods = dict(study.PERIODS)
    for month in range(9, 13):
        start = pd.Timestamp(2026, month, 1)
        dates = (
            start - pd.DateOffset(months=2),
            start - pd.Timedelta(days=1),
            start,
            start + pd.offsets.MonthEnd(0),
        )
        a, b, c, d = [x.date().isoformat() for x in dates]
        periods[f"{month}월 직전 두 달"] = (a, b)
        periods[f"{month}월"] = (c, min(study.SNAPSHOT, d))
    out = []
    for (panel, former), group in rows.groupby(["panel", "former"]):
        for period, (start, end) in periods.items():
            out.append(
                dict(
                    panel=panel,
                    former=former,
                    period=period,
                    start=start,
                    end=end,
                    **summary(group, start, end),
                )
            )
    return pd.DataFrame(out)


def case(prices):
    d = prices.loc[:, ["SOXX", "CIBR"]].copy()
    d["SOXX_CIBR"] = d.SOXX / d.CIBR
    out = d.copy()
    for n in (1, 5, 20):
        out = out.join(d.pct_change(n, fill_method=None).mul(100).add_suffix(f"_r{n}"))
    hi = d.shift(1).rolling(20).max()
    out = out.join(((d / hi - 1) * 100).add_suffix("_from_prev_high"))
    return out.loc[study.START :].reset_index()


def main():
    tag = manifest.sha12(manifest.verify(HERE / "inputs_manifest.json"))
    cat = pd.read_csv(HERE.parent / "catalog.csv", keep_default_na=False)
    prices = pd.read_csv(HERE.parent / "closes.csv", index_col="date", float_precision="round_trip")
    alt = pd.read_csv(HERE.parent / "checks/price/yahoo.csv", index_col="date")
    book, indiv = study.boards(cat, prices)
    table = events(book, indiv, prices)
    stats = summarize(table)
    pair = case(prices)
    altpair = case(alt)
    pd.testing.assert_series_equal(pair.date, altpair.date)
    nums = [k for k in pair if "_r" in k or k.endswith("prev_high")]
    diff = (pair[nums] - altpair[nums]).abs()
    if diff.isna().any().any() or diff.max().max() > 0.05:
        raise ValueError("Check SOXX / CIBR prices")
    for name, df in (("events", table), ("summary", stats), ("pair", pair)):
        df.to_csv(HERE / f"{name}.csv", index=False, float_format="%.9g", lineterminator="\n")
    print(tag, "events", len(table), "max difference (pp)", diff.max().max())
    print(stats[stats.period.isin(study.PERIODS)].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
