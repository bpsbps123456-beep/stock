"""Npay KRX cash KOSPI data and the conditions shared by the study and desk."""

from __future__ import annotations

import ast

import pandas as pd
import requests


PRICE_URL = "https://fchart.stock.naver.com/siseJson.nhn"
FLOW_URL = "https://stock.naver.com/api/domestic/market/trend/daily"
FLOW_PAGE = "https://stock.naver.com/market/stock/kr/trend/trader"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": FLOW_PAGE}
INSTITUTIONS = ("1000", "2000", "3000", "3100", "4000", "5000", "6000")
FLOW_COLUMNS = ("foreign_krw", "institution_krw", "individual_krw", "other_krw", "broker_krw", "pension_krw")
PRICE_WINDOW = 20
SELL_STREAK = 3
DRAWDOWN_LIMIT = 0.08


def fetch_prices(session: requests.Session, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    response = session.get(
        PRICE_URL,
        params={
            "symbol": "KOSPI", "requestType": 1, "timeframe": "day",
            "startTime": first.strftime("%Y%m%d"), "endTime": last.strftime("%Y%m%d"),
        },
        timeout=30,
    )
    response.raise_for_status()
    rows = ast.literal_eval(response.text.strip())[1:]
    prices = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "frgn"])
    prices["date"] = pd.to_datetime(prices["date"], format="%Y%m%d")
    prices = prices.drop(columns=["volume", "frgn"]).set_index("date").sort_index().loc[first:last]
    o, h, l, c = (prices[name] for name in ("open", "high", "low", "close"))
    valid = (0 < l) & (l <= o) & (l <= c) & (h >= o) & (h >= c) & (h < float("inf"))
    if prices.index.has_duplicates or not valid.all():
        raise ValueError("코스피 일봉 날짜 또는 OHLC 값 오류")
    return prices


def fetch_flows(session: requests.Session, first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    rows = []
    page = 0
    first_key, last_key = (day.strftime("%Y%m%d") for day in (first, last))
    while True:
        response = session.get(
            FLOW_URL,
            params={
                "tradeType": "KRX", "marketType": "KOSPI", "bizdate": last_key,
                "startIdx": page, "pageSize": 200,
            },
            timeout=30,
        )
        response.raise_for_status()
        batch = response.json()["content"]
        if not batch:
            break
        for item in batch:
            if not first_key <= item["bizdate"] <= last_key:
                continue
            day = pd.to_datetime(item["bizdate"], format="%Y%m%d")
            flows = {row["investorGubun"]: int(row["diffValue"]) for row in item["netAmounts"]}
            if len(flows) != len(item["netAmounts"]):
                raise ValueError(f"{day.date()} 투자자 그룹 중복")
            institution = sum(flows[group] for group in INSTITUTIONS)
            other = flows["7100"] + flows["9001"]
            if flows.get("7000", 0):
                raise ValueError(f"{day.date()} 정부 순매수액 분류 확인 필요")
            # The feed rounds each investor group to millions of won.
            if abs(flows["9000"] + institution + flows["8000"] + other) > 6_000_000:
                raise ValueError(f"{day.date()} 투자자별 순매수액 합계 오류")
            rows.append((day, flows["9000"], institution, flows["8000"], other, flows["1000"], flows["6000"]))
        if batch[-1]["bizdate"] <= first_key:
            break
        page += 1
    data = pd.DataFrame(rows, columns=["date", *FLOW_COLUMNS])
    data["date"] = pd.to_datetime(data["date"])
    data = data.set_index("date").sort_index()
    if data.index.has_duplicates:
        raise ValueError("코스피 일별 수급 날짜 중복")
    return data


def peak_drawdown(close: pd.Series) -> pd.Series:
    return close / close.rolling(PRICE_WINDOW).max() - 1


def in_low_zone(drawdown: pd.Series) -> pd.Series:
    return drawdown.le(-DRAWDOWN_LIMIT + 1e-12)


def foreign_turn(foreign: pd.Series) -> pd.Series:
    return foreign.gt(0) & foreign.shift(1).rolling(SELL_STREAK).max().lt(0)
