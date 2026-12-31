"""업종 ETF 관찰 화면. 기본 실행은 고정본, --refresh는 이 PC의 별도 최신본을 만든다."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import webbrowser

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from data.derived.analysis.sector_etf_20261231 import collect, study
from data.derived.analysis.sector_etf_20261231.collect import HERE, START, sa


def rows(x):
    return json.loads(x.to_json(orient="records", double_precision=10, force_ascii=False))


def payload(cat, prices, flow, label, warnings):
    book, _ = study.boards(cat, prices)
    all_days = prices.index.tolist()
    ix = max(all_days.index(START) if START in all_days else 0, len(all_days) - 252)
    if ix < 65:
        raise ValueError("표시 전 65거래일을 확보하지 못함")
    days = all_days[ix:]
    holdings = cat.set_index("ticker")
    data = dict(
        days=days,
        vintage=cat.vintage.max(),
        label=label,
        warnings=warnings,
        catalog=rows(cat.drop(columns="vintage")),
        flows=rows(flow),
        panels={},
        prices=json.loads(prices.iloc[ix - 60 :].to_json(orient="values", double_precision=10)),
    )
    for k, board in book.items():
        series = {}
        for code, name in sorted(board["names"].items()):
            group = holdings.loc[code, "key"] if k == "sector" else code
            members = board["members"][code]
            if k == "sector":
                members = sorted(cat.loc[(cat.kind == "sector") & (cat.key == group), "ticker"])
            d = dict(label=name, group=group, members=members)
            for w in (1, *study.WINDOWS):
                x = board["returns"][w][code].loc[days]
                d["r" + str(w)] = json.loads(x.to_json(orient="values", double_precision=7))
                if w in study.WINDOWS:
                    ranks = board["ranks"][w][code].loc[days]
                    d["p" + str(w)] = ranks.fillna(0).astype(int).tolist()
                    if k == "theme":
                        d["b" + str(w)] = board["winners"][w][code].loc[days].astype(int).tolist()
                        d["n" + str(w)] = board["nums"][w][code].loc[days].astype(int).tolist()
            series[code] = d
        trails = {}
        for (w, n), result in board["trails"].items():
            t = result.loc[days]
            if t.leader.isna().any():
                raise ValueError("준비 기간에 1위가 성립하지 않음")
            events = [[i, r.prior, r.leader] for i, r in enumerate(t.itertuples()) if r.change]
            trails[f"{w}-{n}"] = dict(
                events=events, leader=t.leader.tolist(), age=t.age.astype(int).tolist()
            )
        data["panels"][k] = dict(series=series, trails=trails)
    return data


def render(data):
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # 외부 펀드 이름이 태그 경계를 넘지 못한다.
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (HERE / "layout.html").read_text(encoding="utf-8")
    if template.count("__MARKET_DATA__") != 1:
        raise ValueError("화면 템플릿 확인 필요")
    return template.replace("__MARKET_DATA__", encoded)


def live_dir():
    root = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
    return (Path(root) if root else Path.home() / ".cache") / "GBRC" / "sector-etf"


def update(dst):
    # 데스크의 미국 거래 달력과 폐장 후 20분 기준을 그대로 사용한다.
    day = sa.timing()["decision"]
    dates = sa.sessions_ending(day, 355)
    first = max("2026-02-02", dates[0][0])
    backup = pd.read_csv(HERE / "catalog.csv", keep_default_na=False)
    cat, prices, flow, warnings = collect.download(day, first=first, backup=backup)
    doc = render(
        payload(
            cat,
            prices,
            flow,
            "수동 갱신 · " + sa._kst(sa._ts())[:16].replace("T", " ") + " KST",
            warnings,
        )
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=dst.parent, delete=False, encoding="utf-8", newline="\n"
        ) as f:
            temp = Path(f.name)
            f.write(doc)
        temp.replace(dst)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print("미국 마감", day, "ETF", len(cat) - 2, "개")
    for message in warnings:
        print(message)


def main():
    ap = argparse.ArgumentParser(description="업종 ETF 주도권 관찰")
    ap.add_argument("--refresh", action="store_true", help="수동 갱신, 고정 연구 파일은 유지")
    ap.add_argument("--open", action="store_true", help="완성된 문서를 기본 브라우저에서 열기")
    opts = ap.parse_args()
    study_file = HERE / "monitor.html"
    failed = False
    if opts.refresh:
        dst = live_dir() / "monitor.html"
        try:
            update(dst)
        except Exception as exc:
            failed = True
            print(
                "갱신 실패. 마지막 저장 화면의 기준일을 확인하세요.",
                type(exc).__name__,
                str(exc)[:270],
            )
            if not dst.exists():
                dst = study_file
    else:
        cat, prices, flow, tag = collect.read_study()
        dst = study_file
        doc = render(payload(cat, prices, flow, "고정 기록 · " + tag, []))
        dst.write_text(doc, encoding="utf-8", newline="\n")
        print("고정 연구 화면", tag)
    if opts.open and dst.is_file():
        uri = dst.resolve().as_uri()
        if not webbrowser.open(uri + ("#update-failed" if failed else "")):
            print("기본 브라우저를 열지 못했습니다.")
            return 1
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
