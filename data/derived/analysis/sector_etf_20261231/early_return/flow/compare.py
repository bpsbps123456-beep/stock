"""SOXX와 CIBR의 선행성 해석에 집계일이 끼치는 영향. 일별 과거 자료만 사용한다."""

import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[6]))
from gbrc import manifest
from data.derived.analysis.sector_etf_20261231.early_return import engine as e

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
FLOW = PARENT.parents[1] / "semi_cyber_flow_20261231" / "us_flows.csv"
META = HERE / "inputs_manifest.json"
TICKERS = ("SOXX", "CIBR", "SMH", "SOXQ", "DRAM", "HACK", "IHAK")
LENGTHS = {"first": (0, 1), "rest": (1, 5), "five": (0, 5)}


def inputs():
    m = manifest.verify(PARENT / "inputs_manifest.json")
    return [manifest.ROOT / file["path"] for file in m["files"]] + [
        PARENT / "audit_events.csv",
        FLOW,
    ]


def lock():
    paths = inputs()
    if not META.exists():
        manifest.verify(FLOW.with_name("inputs_manifest.json"))
        manifest.write(
            META,
            paths,
            provider="ETFIQ daily estimated share changes through 2026-12-29, GBRC c7890b728963 cases, Alpaca and Yahoo closes",
        )
    info = manifest.verify(META)
    if manifest.build(paths)["combined_sha256"] != info["combined_sha256"]:
        raise ValueError("순설정 입력 범위 불일치")
    return manifest.sha12(info)


def decode(amount):
    x = re.fullmatch(r"([+−-]?)\$([\d.]+)(m|bn)?(.*)", amount)
    if not x:
        raise ValueError(amount)
    sign, number, unit, tail = x.groups()
    if unit is None and float(number) != 0:
        raise ValueError(amount)
    value = float(number) * (-1 if sign in ("-", "−") else 1) * (1000 if unit == "bn" else 1)
    days = re.search(r"(\d+) trading days", tail)
    if tail and not days and tail != " round trip":
        raise ValueError(amount)
    return value, int(days[1]) if days else 1, tail == " round trip"


def parse_flows(ix):
    source = pd.read_csv(FLOW)
    rows = []
    for obj in source[source.period == "day"].itertuples(index=False):
        end = ix.get_loc(obj.end)
        value, count, trip = decode(obj.amount)
        first = end - count + 1
        rows.append(
            dict(
                symbol=obj.symbol,
                start=ix[first],
                end=obj.end,
                n=count,
                usd_m=value,
                roundtrip=trip,
                label=obj.label,
                first_i=first,
                last_i=end,
            )
        )
    day = pd.DataFrame(rows).sort_values(["symbol", "end"])
    if set(day.symbol) != set(TICKERS):
        raise ValueError("펀드 목록 변경")
    for name, part in day.groupby("symbol"):
        if (part.first_i <= part.last_i.shift(1)).any():
            raise ValueError("기간 중첩 " + name)
        legs = part[part.roundtrip]
        if len(legs) and (len(legs) != 2 or legs.last_i.diff().iat[-1] != 1):
            raise ValueError("왕복 설정 구간 재확인")
    return day


def subtotal(frame, lo, hi):
    rows = frame[(frame.first_i >= lo) & (frame.last_i <= hi)]
    count = int(rows.n.sum())
    if count != hi - lo + 1 or rows.roundtrip.sum() % 2:
        return np.nan
    return round(rows.usd_m.sum(), 6)


def build():
    tag = lock()
    _, _, px, alt, _ = e.prev.load()
    ix = px.index
    events = pd.read_csv(PARENT / "audit_events.csv")
    subset = events.query("panel=='theme' & pool=='former' & id in ['semis','cyber','memory']")
    day = parse_flows(ix)
    book = dict(list(day.groupby("symbol")))
    output = []
    for obs in subset.itertuples(index=False):
        pos = ix.get_loc(obs.day)
        for gap, (start, end) in LENGTHS.items():
            p, q = pos + start, pos + end
            if q + 1 >= len(ix):
                raise ValueError("집계일이 관측 구간 밖")
            values = {}
            for symbol in TICKERS:
                values[symbol + "_price"] = (px.at[ix[q], symbol] / px.at[ix[p], symbol] - 1) * 100
                if symbol in ("SOXX", "CIBR"):
                    values[symbol + "_check"] = (
                        alt.at[ix[q], symbol] / alt.at[ix[p], symbol] - 1
                    ) * 100
            for lag, stamp in enumerate(("count", "prior_nav")):
                lo, hi = p + 1 + lag, q + lag
                flow = {t: subtotal(book[t], lo, hi) for t in TICKERS}
                both = np.isfinite([flow["SOXX"], flow["CIBR"]]).all()
                output.append(
                    dict(
                        day=obs.day,
                        sample=obs.sample,
                        id=obs.id,
                        name=obs.name,
                        span=gap,
                        start=ix[p],
                        end=ix[q],
                        stamp=stamp,
                        display_from=ix[lo],
                        display_to=ix[hi],
                        pair=int(flow["SOXX"] < 0 and flow["CIBR"] > 0) if both else np.nan,
                        **flow,
                        **values,
                    )
                )
    data = pd.DataFrame(output)
    daily = data.drop_duplicates(["day", "span", "stamp"])
    summary = []
    for period, (a, b) in e.PERIODS.items():
        tmp = daily[daily.day.between(a, b) & daily.display_to.between(a, b)]
        for (stamp, gap), frame in tmp.groupby(["stamp", "span"]):
            obs = frame.dropna(subset=["pair"])
            summary.append(
                dict(
                    period=period,
                    stamp=stamp,
                    span=gap,
                    dates=len(frame),
                    known=len(obs),
                    missing=len(frame) - len(obs),
                    opposite=int(obs.pair.sum()),
                    both_in=int(((obs.SOXX > 0) & (obs.CIBR > 0)).sum()),
                    both_out=int(((obs.SOXX < 0) & (obs.CIBR < 0)).sum()),
                    reverse=int(((obs.SOXX > 0) & (obs.CIBR < 0)).sum()),
                    zero=int(((obs.SOXX == 0) | (obs.CIBR == 0)).sum()),
                )
            )
    return tag, day.drop(columns=["first_i", "last_i"]), data, pd.DataFrame(summary)


def matched(data):
    """표시일과 NAV 기준일을 같은 사건일로 비교한다. 묶인 며칠의 금액을 임의 분배하지 않는다."""
    one = data.drop_duplicates(["day", "span", "stamp"])
    out = []
    for period, (a, b) in e.PERIODS.items():
        active = one[one.day.between(a, b) & one.display_to.between(a, b)]
        for phase, g in active.groupby("span"):
            x = g.pivot(index="day", columns="stamp", values="pair").dropna()
            out.append(
                dict(
                    period=period,
                    span=phase,
                    n=len(x),
                    count_hits=int(x["count"].sum()),
                    nav_hits=int(x.prior_nav.sum()),
                    changed=int((x["count"] != x.prior_nav).sum()),
                    both=int((x["count"] * x.prior_nav).sum()),
                    dates=" ".join(x.index),
                )
            )
    return pd.DataFrame(out)


def main():
    tag, day, data, summary = build()
    for name, table in [
        ("daily", day),
        ("windows", data),
        ("summary", summary),
        ("matched", matched(data)),
    ]:
        table.to_csv(HERE / (name + ".csv"), index=False, lineterminator="\n", float_format="%.10g")
    print(tag, len(day), len(data), len(summary))


if __name__ == "__main__":
    main()
