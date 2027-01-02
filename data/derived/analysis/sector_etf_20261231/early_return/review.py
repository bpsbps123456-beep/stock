"""원시세로부터 오프라인 사례 화면에 표시할 경로를 만든다."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.derived.analysis.sector_etf_20261231.early_return import engine as e


def paths(cases, alerts, book, px):
    groups = {
        "rebound": cases.query("panel=='theme' & sample=='rebound'"),
        "former": cases.query("panel=='theme' & sample=='first' & pool=='former'"),
        "other": cases.query("panel=='theme' & sample=='first' & pool=='other'"),
        "main": alerts.query("panel=='theme' & old & rule=='main'"),
    }
    fields = """day name base_name rank rank5 project1 project2 project5 flat_confirm kept
    r5past r20past older5 res5 res_fwd5 participation price_gap day1 leader_day1 rest4 leader_rest4
    fixed5 fixed_base5 next5 leader_next5 to_confirm leader_to_confirm after5 leader_after5
    med_after5 spy_after5 after_open strong_after5 future base10 spy10 med10 sustained
    late10 leader_late10 spy_late10 med_late10 strong_late10 first_day recovery joint end12""".split()
    ranks = book["ranks"][20]
    raw = book["trails"][20, 3].raw
    out = {}
    for mode, table in groups.items():
        records = []
        for row in table.sort_values(["day", "id"]).to_dict("records"):
            d = row["day"]
            i = px.index.get_loc(d)

            def members(k):
                names = book["members"][k]
                usable = px[names].iloc[i - 20 : i + 1].notna().all()
                return usable.index[usable].tolist()

            codes = [members(row["id"]), members(row["base_id"]), ["SPY"]]
            trace = []
            for j in range(i, min(i + 17, len(px))):
                position = ranks.at[px.index[j], row["id"]]
                point = [px.index[j]]
                for names in codes:
                    start = px[names].iloc[i : j + 1]
                    change = (start.iloc[-1] / start.iloc[0] - 1) * 100
                    good = change[start.notna().all()]
                    if len(good) < (1 if names == ["SPY"] else 3):
                        raise ValueError("경로 누락")
                    point.append(float(good.median()))
                point.append(int(position) if pd.notna(position) else None)
                trace.append(point)
            if len(trace) > 5:
                np.testing.assert_allclose(
                    trace[5][1:3], [row["fixed5"], row["fixed_base5"]], atol=1e-6
                )
            values = {k: row[k] for k in fields if k in row}
            values["trace"] = trace
            values["tickers"] = codes[0]
            values["top"] = [book["names"][raw.iat[n]] for n in range(i, min(i + 17, len(px)))]
            # 첫날부터 다음 이틀의 실제 1위와 알림 뒤 실제 복귀는 끝난 날까지만 보인다.
            if mode == "main":
                hits = [
                    j
                    for j in range(i + 1, min(i + 11, len(px) - 2))
                    if raw.iloc[j : j + 3].eq(row["id"]).all()
                ]
                values["found"] = px.index[hits[0] + 2] if hits else None
            records.append(values)
        out[mode] = records
    return out


def render(cases, alerts, tag, cat, px):
    board = e.study.boards(cat, px)[0]["theme"]
    rows = paths(cases, alerts, board, px)

    def compact(value):
        if isinstance(value, dict):
            return {k: compact(v) for k, v in value.items()}
        if isinstance(value, list):
            return list(map(compact, value))
        if pd.isna(value) or value == "":
            return None
        if isinstance(value, float):
            return round(value, 7)
        return value

    payload = json.dumps(
        compact(rows), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = Path(__file__).with_name("view.template.html").read_text(encoding="utf-8")
    if template.count("__DATA__") != 1 or template.count("__TAG__") != 1:
        raise ValueError("표시 자료 자리 확인")
    return template.replace("__TAG__", tag).replace("__DATA__", payload)
