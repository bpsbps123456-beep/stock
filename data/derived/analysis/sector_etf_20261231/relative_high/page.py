"""결과표와 동일한 자료로 만드는 오프라인 사례 열람 화면."""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from data.derived.analysis.sector_etf_20261231.relative_high import analyze as a, diagnostic


def records(tag, px, book, files):
    ix = px.index
    theme = book["theme"]
    cases = []

    def emit(kind, day, num, den, end="", ret=""):
        i = ix.get_loc(day)
        path = px if kind == "pair" else theme["level"]
        names = theme["names"] if kind != "pair" else {"SOXX": "SOXX 반도체", "CIBR": "CIBR 보안"}
        start = i - 20
        stop = min(i + 21, len(ix))
        p = path[num].iloc[start:stop]
        r = p / path[den].iloc[start:stop]
        if not np.isfinite(p).all() or not np.isfinite(r).all():
            raise ValueError((kind, day, num))
        records = []
        for j in range(i, stop):
            result = {"date": ix[j]}
            if j + 5 < len(ix):
                if kind == "pair":
                    values = (px.iloc[j + 5][[num, den]] / px.iloc[j][[num, den]] - 1) * 100
                else:
                    values = theme["returns"][5].iloc[j + 5][[num, den]]
                result.update(until=ix[j + 5], a=float(values[num]), b=float(values[den]))
            if kind != "pair":
                result.update(
                    rank=int(theme["ranks"][20].at[ix[j], num]),
                    baseRank=int(theme["ranks"][20].at[ix[j], den]),
                    lead=theme["names"][theme["trails"][20, 3].leader.iat[j]],
                )
            records.append(result)
        cases.append(
            dict(
                kind=kind,
                num=names[num],
                den=names[den],
                day=day,
                dates=ix[start:stop].tolist(),
                p=p.round(12).tolist(),
                r=r.round(12).tolist(),
                result=records,
                end=end,
                ret=ret,
            )
        )

    for date, num, den in [
        ("2026-12-17", "SOXX", "CIBR"),
        ("2026-10-02", "CIBR", "SOXX"),
        ("2026-09-15", "CIBR", "SOXX"),
    ]:
        emit("pair", date, num, den)
    for v in files["events"].query("panel=='theme'").itertuples(index=False):
        emit(v.sample, v.day, v.id, v.base, v.complete20, v.return_day)
    daily, _ = diagnostic.return_history({"theme": theme}, px)
    for v in daily.loc[daily.both].itertuples(index=False):
        emit("both", v.day, v.id, v.base, v.end5, v.lead_day)
    return dict(tag=tag, cases=cases)


def main():
    data = records(*a.run())
    template = (a.HERE / "layout.html").read_text(encoding="utf-8")
    if template.count("%%DATA%%") != 1:
        raise ValueError("자료 위치 확인 필요")
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    content = template.replace("%%DATA%%", encoded)
    (a.HERE / "review.html").write_text(content, encoding="utf-8", newline="\n")
    print(len(data["cases"]), len(content))


if __name__ == "__main__":
    main()
