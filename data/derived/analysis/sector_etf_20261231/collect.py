"""미국 업종 관찰. ETFIQ 공개 분류·순설정과 Alpaca SIP 수정 일봉을 수집한다."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import re
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from desk import semi_accel as sa
from gbrc import manifest
from watchlist import ROTATION_INDUSTRIES, ROTATION_SECTORS, ROTATION_THEMES

HERE = Path(__file__).resolve().parent
START = "2026-07-01"
SNAPSHOT = "2026-12-30"
INPUTS = ("catalog.csv", "closes.csv", "flows.csv")
BENCH = {"SPY": "미국 대형주", "QQQ": "나스닥100"}
REQUIRED = (
    set(ROTATION_SECTORS)
    | set(ROTATION_INDUSTRIES)
    | set(BENCH)
    | {"CIBR", "SOXX", "HACK", "SMH", "DRAM"}
)
SOURCE = "Alpaca SIP v2 stocks/bars 1Day adjustment=all · ETFIQ categories, core, thematic, flows/aggregates, flows/daily/latest (https://etfiq.com/data/)"


def sessions(first, last):
    return sa.config.market_calendar().sessions_in_range(first, last).strftime("%Y-%m-%d").tolist()


def api(name):
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=2, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504]
                )
            ),
        )
        response = session.get("https://etfiq.com/data/" + name + ".json", timeout=(6, 32))
        response.raise_for_status()
        return response.json()


def iso(x):
    return date.fromisoformat(x).isoformat()


def catalog(categories, core, thematic, last):
    vintage = iso(categories["asOf"])
    names = {row["ticker"]: row for row in [*core, *thematic["funds"]]}
    groups = {code: name for name, code in ROTATION_SECTORS.values()}
    groups["sector-real-estate-global"] = "글로벌 부동산"
    funds = categories["funds"]
    result = []
    for t in sorted(set(funds) | REQUIRED):
        row = funds.get(t, {})
        section = row.get("segment") or ""
        if row.get("category") == "themes" and row.get("deskSegment"):
            key = row["deskSegment"]
            label = ROTATION_THEMES.get(key, key)
            kind = "theme"
        elif row.get("category") == "stocks" and section.startswith("sector-"):
            kind, key, label = "sector", section, groups.get(section, section)
        elif t in ROTATION_INDUSTRIES:
            kind, key, label = "industry", t, ROTATION_INDUSTRIES[t]
        elif t in BENCH:
            kind, key, label = "benchmark", t, BENCH[t]
        elif t not in REQUIRED:
            continue
        else:
            raise ValueError(f"필수 ETF 분류 누락 {t}")
        if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", t) or not re.fullmatch(
            r"[a-zA-Z0-9_-]+", key
        ):
            raise ValueError("알 수 없는 ETF 또는 업종 코드")
        meta = names.get(t, {})
        first = iso(meta["inception"]) if meta.get("inception") else ""
        if first and first > last and t not in REQUIRED:
            continue
        sector = ROTATION_SECTORS.get(t, ("", ""))[0]
        industry = ROTATION_INDUSTRIES.get(t, "")
        if sector and ROTATION_SECTORS[t][1] != key:
            raise ValueError(f"대표 ETF 분류 변경 {t}")
        result.append((t, kind, key, label, sector, industry, meta.get("name", t), first, vintage))
    df = pd.DataFrame(
        result, columns="ticker kind key label sector industry name inception vintage".split()
    )
    if df.query("kind == 'theme'").key.nunique() < 40 or len(df) < 450:
        raise ValueError("ETFIQ 분류 범위가 크게 줄어 갱신을 중지함")
    return df


def flow_data(agg, single, cat, last):
    """그룹 합계(단기 왕복 제외)와 한 ETF의 일간액(왕복 포함)은 다른 행이다."""
    rows = []
    if agg and iso(agg["asOf"]) <= last:
        for kind, kind_key in [("sector", "segment"), ("theme", "theme")]:
            keys = set(cat.loc[cat.kind == kind, "key"])
            for source, info in agg["groups"][kind_key].items():
                key = source if kind == "theme" else agg["meta"][kind_key][source]["segmentId"]
                if key not in keys:
                    continue
                for w in ("1W", "1M"):
                    line, period = info[w], agg["windows"][w]
                    start, end = iso(period["from"]), iso(period["to"])
                    if end > last or end != agg["asOf"] or end < start:
                        raise ValueError("순설정 기준일 불일치")
                    rows.append(
                        (
                            kind,
                            key,
                            w,
                            start,
                            end,
                            period["days"],
                            line.get("flow"),
                            line.get("flowPct"),
                            line["withFlow"],
                            line["complete"],
                            line["funds"],
                            line.get("assetsPct"),
                        )
                    )
    if single and iso(single["asOf"]) <= last:
        universe = set(cat.ticker)
        for x in single["funds"]:
            if (
                x["ticker"] in universe
                and x["status"] == "ok"
                and not x.get("held")
                and x["flowUsd"] is not None
            ):
                rows.append(
                    (
                        "etf",
                        x["ticker"],
                        "1D",
                        single["asOf"],
                        single["asOf"],
                        1,
                        x["flowUsd"],
                        x.get("flowPctOfStartNetAssets"),
                        1,
                        1,
                        1,
                        None,
                    )
                )
    df = pd.DataFrame(
        rows,
        columns="kind key window start end days usd pct included complete funds assets_pct".split(),
    )
    if df.duplicated(["kind", "key", "window"]).any():
        raise ValueError("순설정 중복")
    return df.sort_values(["kind", "key", "window"]).reset_index(drop=True)


def fetch_prices(cat, dates):
    start = pd.Timestamp(dates[0], tz=sa.NY)
    end = min(pd.Timestamp(dates[-1] + " 23:59", tz=sa.NY), sa._ts() - sa.DATA_DELAY)
    headers = sa._headers()
    size = max(1, 9800 // len(dates))
    symbols = cat.ticker.tolist()
    parts = [symbols[i : i + size] for i in range(0, len(symbols), size)]

    def one(part):
        return sa._fetch_window(part, start, end, headers, "1Day", "all")

    quotes = {}
    inception = cat.set_index("ticker").inception.to_dict()
    allowed = set(dates)
    with ThreadPoolExecutor(4) as pool:
        for chunk in pool.map(one, parts):
            for sym, bars in chunk.items():
                prices = {}
                for bar in bars:
                    day = pd.Timestamp(bar["t"]).tz_convert(sa.NY).date().isoformat()
                    if day not in allowed or day < inception[sym]:
                        continue
                    if day in prices:
                        raise ValueError(f"{sym} {day} 날짜 중복")
                    prices[day] = float(bar["c"])
                quotes[sym] = prices
    return pd.DataFrame(quotes, index=dates, columns=symbols, dtype=float).rename_axis("date")


def validate(cat, close, flow, last):
    if (
        cat.ticker.duplicated().any()
        or list(close) != cat.ticker.tolist()
        or not REQUIRED.issubset(close)
        or close.index.tolist() != sessions(close.index[0], last)
    ):
        raise ValueError("달력 또는 ETF 목록이 일치하지 않음")
    if not np.all((np.isfinite(close) & (close > 0)) | close.isna()):
        raise ValueError("양수가 아닌 종가")
    key = close.loc[:, sorted(REQUIRED)]
    # 4월에 설정된 메모리 ETF는 7월 전 60일만 필요하다.
    if key.tail(61).isna().any().any() or key.loc[START:].isna().any().any():
        raise ValueError(
            "필수 ETF 종가 누락 " + str(key.loc[START:].isna().sum().loc[lambda x: x > 0].to_dict())
        )
    if close.iloc[-1].isna().mean() > 0.03:
        raise ValueError("당일 종가가 3% 넘게 비어 있음")
    # ETFIQ는 집계 대상 자산이 부족하면 합계를 비우고 withFlow=0을 돌려준다.
    # 이때 단일 ETF에서 완전한 일별 값이 있었던 개수(complete)는 0보다 클 수 있다.
    if len(flow) and (
        flow.end.max() > last
        or ((flow.complete > flow.included) & flow.usd.notna()).any()
        or (flow.included > flow.funds).any()
        or (flow.complete > flow.funds).any()
    ):
        raise ValueError("수급 일자 또는 집계 범위 오류")


def download(last, *, first="2026-02-02", backup=None):
    dates = sessions(first, last)
    warnings = []

    def optional(name):
        try:
            return api(name)
        except (requests.RequestException, ValueError):
            return None

    with ThreadPoolExecutor(4) as pool:
        parts = list(
            pool.map(
                optional,
                ["categories", "core", "thematic", "flows/aggregates", "flows/daily/latest"],
            )
        )
    categories, core, themes, agg, single = parts
    if not all((categories, core, themes)):
        if backup is None:
            raise ValueError("분류 수신 실패")
        cat = backup.copy()
        warnings.append("새 분류를 받지 못해 기존 ETF 명단으로 계산")
    else:
        cat = catalog(categories, core, themes, last)
    try:
        flows = flow_data(agg, single, cat, last)
    except (KeyError, TypeError, ValueError):
        if backup is None:
            raise
        flows = flow_data(None, None, cat, last)
    if set(flows.window) != {"1D", "1W", "1M"}:
        warnings.append("일부 수급 자료 미수신 또는 시세 기준일 이후 자료라 생략")
    if len(flows) and len([d for d in dates if d > flows.end.min()]) > 3:
        warnings.append(
            "일부 순설정 기준일이 가격보다 3거래일 넘게 늦습니다. 각 표에서 기준일을 확인하세요."
        )
    prices = fetch_prices(cat, dates)
    validate(cat, prices, flows, last)
    return cat, prices, flows, warnings


def read_study():
    m = manifest.verify(HERE / "inputs_manifest.json")
    cat = pd.read_csv(HERE / INPUTS[0], keep_default_na=False)
    prices = pd.read_csv(HERE / INPUTS[1], index_col="date", float_precision="round_trip")
    flow = pd.read_csv(HERE / INPUTS[2], keep_default_na=False, na_values=[""])
    validate(cat, prices, flow, SNAPSHOT)
    return cat, prices, flow, manifest.sha12(m)


def freeze():
    out = HERE / "inputs_manifest.json"
    if out.exists():
        print("기존 연구 원본 유지", manifest.sha12(manifest.verify(out)))
        return
    if sa.timing()["decision"] != SNAPSHOT or any((HERE / name).exists() for name in INPUTS):
        raise ValueError("연구 기준일 또는 기존 원본 확인 필요")
    cat, prices, flows, warnings = download(SNAPSHOT)
    if warnings:
        raise ValueError(warnings)
    for f, frame in zip(INPUTS, (cat, prices, flows)):
        frame.to_csv(HERE / f, index=(f == "closes.csv"), lineterminator="\n")
    m = manifest.write(
        out, [HERE / p for p in INPUTS], provider=SOURCE, fetched_at=sa._kst(sa._ts())
    )
    print(
        manifest.sha12(m),
        prices.shape,
        len(flows),
        "missing last",
        prices.columns[prices.iloc[-1].isna()].tolist(),
    )
    print(cat.groupby("kind").size(), cat[cat.inception == ""].ticker.tolist())
    read_study()


if __name__ == "__main__":
    freeze()
