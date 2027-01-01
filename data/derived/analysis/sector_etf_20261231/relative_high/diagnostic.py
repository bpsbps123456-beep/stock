"""동시 돌파가 드문 이유와 실제 복귀일별 선행 여부. diagnostic.md."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from data.derived.analysis.sector_etf_20261231.relative_high import analyze as a


def waiting(book, px, df):
    rows = []
    ix = px.index
    for v in df.loc[df["sample"] == "screen"].itertuples(index=False):
        b = book[v.panel]
        d = ix.get_loc(v.day)
        lead = b["trails"][20, 3].leader
        arrived = ix.get_loc(v.return_day) if v.return_day else None
        next_id = lead.iat[ix.get_loc(v.last_lead) + 1]
        assert v.id != next_id
        for ref, base in (("fixed", v.base), ("successor", next_id), ("SPY", "SPY")):
            m = b["level"][v.id]
            other = px.SPY if ref == "SPY" else b["level"][base]
            pg, rg = a.above(m).iloc[d : d + 21], a.above(m / other).iloc[d : d + 21]
            if pg.isna().any() or rg.isna().any():
                raise ValueError((v.panel, v.day, v.id, base))
            item = dict(
                panel=v.panel,
                day=v.day,
                id=v.id,
                name=v.name,
                ref=ref,
                base=base,
                complete20=v.complete20,
                return_day=v.return_day,
            )
            yes = pg.gt(a.EPS) & rg.gt(a.EPS)
            for kind, flag in (("price", pg.gt(a.EPS)), ("ratio", rg.gt(a.EPS)), ("both", yes)):
                hits = flag.index[flag]
                early = hits[0] if len(hits) else ""
                where = ix.get_loc(early) if early else None
                label = "pending"
                if v.complete20:
                    if arrived is not None:
                        label = (
                            "none"
                            if where is None
                            else "before"
                            if where < arrived
                            else "same"
                            if where == arrived
                            else "after"
                        )
                    else:
                        label = "false_alarm" if early else "quiet"
                item.update(
                    {
                        kind + "_date": early,
                        kind + "_result": label,
                        kind + "_lead": arrived - where if arrived and early else np.nan,
                    }
                )
            item["rs_day0"] = rg.iloc[0]
            if pd.notna(v.price_seen):
                item["rs_at_price"] = rg.at[v.price_seen]
            rows.append(item)
    return pd.DataFrame(rows)


def return_history(book, px):
    """선행 여부는 매일 한 번씩, 분모는 그날까지의 자료에서 고른다."""
    ix = px.index
    days, returns = [], []
    for panel, b in book.items():
        lv = b["level"]
        path = b["trails"][20, 3]
        trail = path.leader
        p = a.above(lv)
        r = {base: a.above(lv.div(lv[base], axis=0)) for base in trail.loc[a.START :].unique()}
        for i in range(ix.get_loc(a.START), len(ix)):
            base = trail.iat[i]
            old = set(trail.iloc[i - 60 : i].dropna())
            day = ix[i]
            if base != trail.iat[i - 1] and base in old:
                future = trail.iloc[i + 1 :]
                swaps = future.index[future.ne(base)]
                end = swaps[0] if len(swaps) else ""
                returns.append(
                    dict(
                        panel=panel,
                        day=day,
                        id=base,
                        name=b["names"][base],
                        before=trail.iat[i - 1],
                        start5=ix[i - 5],
                        end=end,
                        distance=ix.get_loc(end) - i if end else np.nan,
                        still5=int(trail.iat[i + 5] == base) if i + 5 < len(ix) else np.nan,
                    )
                )
            for key in sorted(old - {base}):
                pg, rg = p.at[day, key], r[base].at[day, key]
                if pd.isna(pg) or pd.isna(rg):
                    raise ValueError((day, key, base))
                ready = i + 5 < len(ix)
                ahead = trail.iloc[i + 1 : i + 6]
                dates = ahead.index[ahead.eq(key)]
                earned = b["returns"][5].iloc[i + 5] if ready else None
                now_rank = b["ranks"][20].at[day, key]
                new_top = now_rank == 1 and path.raw.iat[i - 1] != key
                days.append(
                    dict(
                        panel=panel,
                        day=day,
                        id=key,
                        base=base,
                        price=pg > a.EPS,
                        ratio=rg > a.EPS,
                        both=pg > a.EPS and rg > a.EPS,
                        price_gap=pg,
                        ratio_gap=rg,
                        rank=now_rank,
                        top=now_rank == 1,
                        new_top=new_top,
                        confirmed=int(trail.iat[i + 2] == key)
                        if new_top and i + 2 < len(ix)
                        else np.nan,
                        base_rank=b["ranks"][20].at[day, base],
                        end5=ix[i + 5] if ready else "",
                        led5=int(bool(len(dates))) if ready else np.nan,
                        lead_day=dates[0] if ready and len(dates) else "",
                        r5=earned[key] if ready else np.nan,
                        base5=earned[base] if ready else np.nan,
                    )
                )
    daily = pd.DataFrame(days)
    for hit in returns:
        group = daily[
            (daily.panel == hit["panel"])
            & (daily.id == hit["id"])
            & (daily.day >= hit["start5"])
            & (daily.day < hit["day"])
        ]
        for kind in ("price", "ratio", "both", "top", "new_top"):
            flagged = group.loc[group[kind]]
            hit[kind + "_early"] = ",".join(flagged.day)
    return daily, pd.DataFrame(returns)


def pair_first(px):
    """두 ETF 중 가격 돌파가 시작된 날. 테마 선두 여부와 무관한 비교."""
    rows = []
    ix = px.index
    for key, base in (("SOXX", "CIBR"), ("CIBR", "SOXX")):
        pg = a.above(px[key])
        rg = a.above(px[key] / px[base])
        marks = pg.gt(a.EPS) & pg.shift().le(a.EPS)
        prev = -5
        for i in np.flatnonzero(marks):
            if i - prev < 5:
                continue
            prev = i
            if ix[i] < a.START:
                continue
            result = dict(
                day=ix[i],
                id=key,
                base=base,
                price_gap=pg.iat[i],
                ratio_gap=rg.iat[i],
                both=rg.iat[i] > a.EPS,
                end5="",
            )
            if i + 5 < len(ix):
                u, v = (100 * (px[k].iat[i + 5] / px[k].iat[i] - 1) for k in (key, base))
                result.update(
                    end5=ix[i + 5], r5=u, base5=v, gap5=u - v, up_win=int(u > 0 and u > v)
                )
            rows.append(result)
    return pd.DataFrame(rows)


def opportunity_summary(daily, returns):
    """날짜별 관찰과 실제 복귀일의 분모가 서로 다르다."""
    stats = []
    for panel in a.study.TITLES:
        for name, (first, last) in a.PERIODS.items():
            g = daily[
                (daily.panel == panel)
                & daily.day.between(first, last)
                & daily.end5.between(first, last)
            ]
            h = returns[
                (returns.panel == panel)
                & returns.start5.between(first, last)
                & returns.day.between(first, last)
            ]
            for kind in ("price", "ratio", "both", "top", "new_top"):
                t = g[g[kind]]
                stats.append(
                    dict(
                        panel=panel,
                        period=name,
                        kind=kind,
                        eligible=len(g),
                        alerts=len(t),
                        led5=int(t.led5.sum()),
                        not_led5=int(len(t) - t.led5.sum()),
                        at_top=int(t.top.sum()),
                        confirmed=int(t.confirmed.sum()) if kind == "new_top" else np.nan,
                        up_win5=int(((t.r5 > 0) & (t.r5 > t.base5)).sum()),
                        mean_gap5=(t.r5 - t.base5).mean(),
                        returns=len(h),
                        prior=h[kind + "_early"].ne("").sum(),
                    )
                )
    return pd.DataFrame(stats)


def timing_summary(wait, returns):
    rows = []
    for panel in a.study.TITLES:
        for period, (first, last) in a.PERIODS.items():
            w = wait[
                (wait.panel == panel)
                & wait.day.between(first, last)
                & wait.complete20.between(first, last)
            ]
            h = returns[
                (returns.panel == panel)
                & returns.start5.between(first, last)
                & returns.day.between(first, last)
            ]
            for key in ("price", "ratio", "both"):
                for ref, g in w.groupby("ref"):
                    labels = g[key + "_result"]
                    passed = g[labels == "before"]
                    rows.append(
                        dict(
                            panel=panel,
                            period=period,
                            source=ref,
                            kind=key,
                            n=len(g),
                            events_return=int(g.return_day.ne("").sum()),
                            days_return=g.loc[g.return_day.ne(""), "return_day"].nunique(),
                            prior=int((labels == "before").sum()),
                            prior_days=passed.return_day.nunique(),
                            same=int((labels == "same").sum()),
                            late=int((labels == "after").sum()),
                            no_alarm=int((labels == "none").sum()),
                            false=int((labels == "false_alarm").sum()),
                        )
                    )
                rows.append(
                    dict(
                        panel=panel,
                        period=period,
                        source="recoveries",
                        kind=key,
                        days_return=len(h),
                        prior_days=int(h[key + "_early"].ne("").sum()),
                    )
                )
    return pd.DataFrame(rows)


def compute(book, px, df):
    wait = waiting(book, px, df)
    daily, restore = return_history(book, px)
    return dict(
        wait=wait,
        observations=daily,
        pair_first=pair_first(px),
        recoveries=restore,
        timing=timing_summary(wait, restore),
        opportunities=opportunity_summary(daily, restore),
    )


def main():
    tag, px, book, main_data = a.run()
    data = compute(book, px, main_data["events"])
    for name, tab in data.items():
        tab.to_csv(a.HERE / (name + ".csv"), index=False, float_format="%.10g", lineterminator="\n")
    print(tag)
    print(data["recoveries"].query("panel=='theme'").to_string(index=False))
    print(data["timing"].query("panel=='theme' & period=='7월 이후'").to_string(index=False))


if __name__ == "__main__":
    main()
