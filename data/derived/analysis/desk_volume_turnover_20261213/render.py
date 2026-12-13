"""Write a portable comparison using the same underlying daily accounts."""

from __future__ import annotations
import argparse
import json

import pandas as pd

import turnover as t
import ledger as l
import evidence as e
import split as h
from robust import A, B

TEMPLATE = t.OUT / "chart.html.in"
CHART = t.OUT / "compare.html"
LABELS = {
    t.BASE.name: (
        "기존 5개",
        "25위 안에 든 종목을 남기고 매일 빈자리를 채웁니다. 변동성이 낮을수록 더 배분하고 한 종목에 최대 25%까지 둡니다.",
    ),
    A.name: (
        "4개 이탈 · 15위",
        "5개 중 4개 이상이 35위 밖이면 15위 안의 종목만 남기고 채워 20%씩 배분합니다.",
    ),
    B.name: (
        "4개 이탈 · 25위",
        "5개 중 4개 이상이 35위 밖이면 25위 안의 종목만 남기고 채워 20%씩 배분합니다.",
    ),
    e.BATCH.name: (
        "3개 이탈 · 25위",
        "5개 중 3개 이상이 25위 밖이면 25위 안의 종목만 남기고 기존 방식으로 배분합니다.",
    ),
    t.MAIN.name: (
        "하루 최대 2개",
        "기존 방식의 하루 교체 한도를 2개로 줄입니다. 명단이 바뀌면 다섯 종목의 비중을 다시 맞춥니다.",
    ),
    t.KEEP.name: (
        "2개 · 수량 유지",
        "하루 최대 2개를 교체하고 남은 종목은 25% 초과분만 줄입니다. 남는 자금은 달러로 둡니다.",
    ),
    "time5": (
        "TIME 상대강도",
        "TIME 보유 종목 중 최근 60거래일간 QQQ가 하락한 날의 초과수익으로 뽑습니다. 보유 종목은 10위 안에서 우선 유지합니다.",
    ),
}


def data():
    p = t.panel()
    v = t.Selector(t.pair.Features(p))
    h.attach(p)
    summary = pd.concat(
        [
            t.table("detail"),
            *[t.table("split_" + k).assign(method=k) for k in ("open", "quote", "lag")],
        ]
    )
    spans = {
        "new11": (p.nov, p.nov),
        "new12": (p.dec, p.dec),
        "Q4": (None, p.oct),
        "Nov+": (None, p.nov),
        "Dec": (None, p.dec),
    }
    accounts = {}
    for period, (start, lo) in spans.items():
        items = {}
        for label in LABELS:
            groups = (
                e.time_new(v, start)
                if label == "time5"
                else l.models(v, h.Dual.parse(label), start=start)
            )
            paths = []
            for k in ("open", "quote", "lag"):
                cases = l.paths(v, groups, k)
                dest = summary[
                    (summary.name == label) & (summary.method == k) & (summary.period == period)
                ]
                assert len(dest) == 1
                stat = l.stat(cases, lo, p.t)
                for key in ("ret", "dd", "turn", "trades", "fee10", "fee25"):
                    t.pair.close(stat[key], dest.iloc[0][key])
                for path in cases:
                    paths.append(
                        [
                            [
                                round(path.krw[i] * 1e10),
                                round(path.turn[i] * 1e9),
                                int(path.trades[i]),
                            ]
                            for i in range(lo, p.t)
                        ]
                    )
            assert len(paths) == 5
            items[label] = paths
        accounts[period] = dict(days=list(p.days[lo:]), items=items)
    design = t.table("split_gate")
    universe = pd.concat([t.table("gate"), design[design.additional]]).set_index("name")
    assert len(universe) == 840 and universe.index.is_unique
    scatter = {}
    for source in ("open", "quote"):
        all_data = pd.concat([t.table(source), t.table("split_" + source)])
        for k in ("new11", "Q4", "new12"):
            f = all_data[all_data.period == k].set_index("name").loc[universe.index]
            scatter[source + k] = [
                [round(x.trades, 3), round(x.ret, 8), round(x.dd, 8), round(x.turn, 4)]
                for x in f.itertuples()
            ]
    switched = {}
    for (mode, period), g in t.table("defense").groupby(["method", "period"]):
        if period not in ("Q4", "Nov+", "Dec"):
            continue
        switched[mode + period] = {
            r.name: [r.ret, r.dd, r.active, r.trades, r.turn] for r in g.itertuples()
        }
        assert len(switched[mode + period]) == 6
    return dict(
        labels=LABELS,
        defense=switched,
        accounts=accounts,
        keys=universe.index.tolist(),
        passes=universe[universe.passed].index.tolist(),
        scatter=scatter,
    )


def build(write=False):
    packed = json.dumps(data(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf8")
    assert template.count("__MODEL_DATA__") == 1 and "</script" not in packed
    src = template.replace("__MODEL_DATA__", packed).encode()
    if write:
        CHART.write_bytes(src)
    assert CHART.read_bytes() == src
    print("Verified standalone comparison", len(src))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    build(parser.parse_args().write)
