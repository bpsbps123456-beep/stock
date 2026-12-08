"""데스크 전략 위에 회복력 약화 지표 대응을 얹은 7월 이후 원화 비교(미국 6/30 종가 → 12/7 종가).

지표: premarket_recovery_20261204/recovery.pine '회복력 약화와 하루·이틀 확인'(2026-12-04 Codex, 근거 recovery_loss_20261204).
대응(연구 정의 그대로):
  - 경고 = 단기 상승·회복 우세 장세에서 당일 첫 하락이 한 시간 넘게 절반선을 못 되찾음(SOXX 1%, QQQ 0.5% 하락 기준).
  - '첫날 실패'면 그날 정규장 종가 뒤, '장중 즉시'면 경고 5분 뒤의 한국 08:00~23:55 첫 5분봉에 판다.
  - 다시 사는 때는 연구의 비교 시점인 경고 두 번째 다음 거래일 한국 23:55다.
얹는 방식(이 연구의 정의):
  - 매도 시각에 데스크 전략의 보유 전부를 팔고 달러 현금으로 둔다. 차트에 뜬 경고를 모두 따른다(연구의 겹침 제외 없이).
    이미 나가 있는데 새 매도가 나오면 재매수 시각을 늦은 쪽으로 미룬다.
  - 재매수 시각에 데스크 전략의 그날 비중대로 다시 산다. 나가 있는 동안의 데스크 결정은 재매수 때 한꺼번에 반영된다.
  - 종목 가격은 그 시각 Alpaca 5분봉(SIP·BOATS, 분할 조정)으로 매긴다. 그 시각 봉이 있으면 시가, 없으면 직전 봉 종가,
    그것도 없으면 일봉(매도는 직전 종가, 재매수는 그날 시가)이다. 편도 0.1% 비용(데스크 원장과 같음).
데스크 전략 경로와 가격·환율·ETF는 desk_indicator_july_20261208/code/overlay.py의 Panel을 그대로 쓴다(원장 재현 검사 포함).
  py resilience.py fetch   # 종목 5분봉 받기(cache/stocks/)
  py resilience.py         # 계산 → ../daily.csv, ../summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ANALYSIS = HERE.parents[1]
sys.path.insert(0, str(ANALYSIS / "desk_indicator_july_20261208" / "code"))
sys.path.insert(0, str(ANALYSIS / "alpaca_sip"))
import overlay as prior  # noqa: E402  (Panel: 데스크 전환·주간 경로, 가격, 환율)
from fetch_alpaca import URL, Pace, keys  # noqa: E402

EVENTS = OUT / "events.csv"
STOCKS = OUT / "cache" / "stocks"
SEOUL, NY = "Asia/Seoul", "America/New_York"
START, LAST_US = prior.START, prior.LAST_US
BAR = pd.Timedelta(minutes=5)
CUTOFF = pd.Timestamp("2026-12-08T04:55:00Z")
VARIANTS = {                       # 이름: (신호 종목, 모드, 대응)
    "SOXX 프리장·첫날 종가": ("SOXX", "pre", "day1"),
    "QQQ 프리장·첫날 종가": ("QQQ", "pre", "day1"),
    "SOXX 24시간·장중 즉시": ("SOXX", "full", "intraday"),
    "QQQ 24시간·장중 즉시": ("QQQ", "full", "intraday"),
}
MAIN = "SOXX 프리장·첫날 종가"


def windows(ledger: pd.DataFrame, symbol: str, mode: str, action: str, selected_only=False):
    rows = ledger[(ledger.symbol == symbol) & (ledger["mode"] == mode) & ledger[action + "_sell"].eq(True)
                  & ledger[action + "_at"].notna()]
    if selected_only:
        rows = rows[rows.selected.eq(True)]
    out = []
    for r in rows.itertuples():
        sale = pd.Timestamp(getattr(r, action + "_at")).tz_convert("UTC")
        buy = pd.Timestamp(f"{r.terminal_date} 23:55", tz=SEOUL).tz_convert("UTC")
        out.append((sale, buy, r.date))
    out.sort()
    merged = []
    for sale, buy, date in out:
        if merged and sale < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(buy, merged[-1][1]), merged[-1][2] + [date])
        else:
            merged.append((sale, buy, [date]))
    return merged


class Clock:
    """Locate a UTC instant against the desk's US sessions: ('night', i) before day i's open, ('day', i) inside it."""

    def __init__(self, days):
        cal = xcals.get_calendar("XNYS")
        self.days = days
        self.open = [cal.session_open(pd.Timestamp(d)) for d in days]
        self.close = [cal.session_close(pd.Timestamp(d)) for d in days]

    def where(self, t):
        for i, c in enumerate(self.close):
            if t < c:
                return ("night" if t <= self.open[i] else "day"), i
        return None, None


def held_tickers(p, under, clock, wins):
    need = set()
    for sale, buy, _ in wins:
        for t in (sale, buy):
            kind, i = clock.where(t)
            if i is None:
                continue
            for k in {max(i - 1, 0), i}:
                need |= {p.tickers[j] for j in np.flatnonzero(under[k] > 0)}
    return need


def fetch(symbols, start, end):
    STOCKS.mkdir(parents=True, exist_ok=True)
    headers, pace = keys(), Pace()
    for feed in ("sip", "boats"):
        params = {"symbols": ",".join(sorted(symbols)), "timeframe": "5Min", "start": start.isoformat(),
                  "end": end.isoformat(), "limit": 10000, "adjustment": "split", "feed": feed}
        rows = []
        with requests.Session() as session:
            while True:
                pace.wait()
                response = session.get(URL, params=params, headers=headers, timeout=60)
                response.raise_for_status()
                page = response.json()
                for symbol, bars in (page.get("bars") or {}).items():
                    rows.extend({"symbol": symbol, **bar} for bar in bars)
                token = page.get("next_page_token")
                if not token:
                    break
                params["page_token"] = token
        data = pd.DataFrame(rows).rename(columns={"t": "start", "o": "open", "c": "close"})
        data["start"] = pd.to_datetime(data["start"], utc=True)
        data = data[["symbol", "start", "open", "close"]].sort_values(["symbol", "start"])
        data.to_parquet(STOCKS / f"{feed}.parquet")
        print(f"{feed}: {len(data):,} bars, {data.symbol.nunique()} of {len(symbols)} symbols", flush=True)


class Tape:
    def __init__(self):
        parts = [pd.read_parquet(STOCKS / f"{feed}.parquet") for feed in ("sip", "boats")]
        data = pd.concat(parts).sort_values(["symbol", "start"]).drop_duplicates(["symbol", "start"], keep="first")
        self.by = {s: g.set_index("start") for s, g in data.groupby("symbol")}
        self.used = {"bar_open": 0, "prior_close": 0, "daily": 0}

    def price(self, ticker, t, fallback):
        g = self.by.get(ticker)
        if g is not None:
            if t in g.index:
                self.used["bar_open"] += 1
                return float(g.at[t, "open"])
            before = g.loc[t - pd.Timedelta(days=4):t - BAR]
            if len(before):
                self.used["prior_close"] += 1
                return float(before.close.iloc[-1])
        self.used["daily"] += 1
        return fallback


def ratio(a, b):
    return a / b if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0 else 1.0


def simulate(p, dec, tgt, under, wins, clock, tape, cost):
    """USD close equity with whole-book exits; holdings h are open-valued like prior.simulate."""
    n, m = len(p.days), len(p.tickers)
    plan = {}                                     # day -> list of (kind, phase, time)
    for sale, buy, _ in wins:
        for kind, t in (("sale", sale), ("buy", buy)):
            phase, i = clock.where(t)
            if i is not None:
                plan.setdefault(i, []).append((t, kind, phase))
    h, cash, out = np.zeros(m), 1.0, False
    equity, invested = np.zeros(n), np.zeros(n)
    for i in range(n):
        r = i + 1
        todo = sorted(plan.get(i, []))
        for t, kind, phase in [x for x in todo if x[2] == "night" and x[1] == "sale"]:
            if not out:
                value = sum(h[j] * ratio(tape.price(p.tickers[j], t, p.cls[r - 1, j]), p.opn[r - 1, j])
                            for j in np.flatnonzero(h > 0))
                cash += value * (1 - cost)
                h[:] = 0.0
                out = True
        if i > 0:
            o0, o1 = p.opn[r - 1], p.opn[r]
            ret = np.where(np.isfinite(o0) & np.isfinite(o1) & (o0 > 0), o1 / np.where(o0 > 0, o0, 1) - 1, 0.0)
            h = h * (1 + ret)
        for t, kind, phase in [x for x in todo if x[2] == "night" and x[1] == "buy"]:
            if out:
                h, cash = buy_back(p, under[i], cash, t, tape, cost, r)
                out = False
        if dec[i] and not out:
            e = h.sum() + cash
            new = tgt[i] * e
            traded = np.abs(new - h).sum()
            h, cash = new, e - new.sum()
            if traded:
                f = 1 - cost * traded / e
                h, cash = h * f, cash * f
        for t, kind, phase in [x for x in todo if x[2] == "day"]:
            if kind == "sale" and not out:
                value = sum(h[j] * ratio(tape.price(p.tickers[j], t, p.opn[r, j]), p.opn[r, j])
                            for j in np.flatnonzero(h > 0))
                cash += value * (1 - cost)
                h[:] = 0.0
                out = True
            elif kind == "buy" and out:
                h, cash = buy_back(p, under[i], cash, t, tape, cost, r)
                out = False
        o, c = p.opn[r], p.cls[r]
        intraday = np.where(np.isfinite(o) & np.isfinite(c) & (o > 0), c / np.where(o > 0, o, 1) - 1, 0.0)
        equity[i] = (h * (1 + intraday)).sum() + cash
        invested[i] = 0.0 if out else 1.0
    return equity, invested


def buy_back(p, weights, cash, t, tape, cost, r):
    """Buy the desk's weights of today at time t; returns open-valued holdings and the cash left."""
    h = np.zeros(len(p.tickers))
    spend = weights * cash
    for j in np.flatnonzero(spend > 0):
        px = tape.price(p.tickers[j], t, p.opn[r, j])
        h[j] = spend[j] * (1 - cost) * ratio(p.opn[r, j], px)
    return h, cash - spend.sum()


def main():
    p = prior.Panel()
    ledger = pd.read_csv(EVENTS)
    clock = Clock(p.days)
    plans = {"switch": p.switch_plan(), "base": p.weekly_plan()}
    under, paths = {}, {}
    for name, (dec, tgt, _) in plans.items():
        eq, w, _, _ = prior.simulate(p, dec, tgt, 0.001)
        under[name], paths[name] = w, prior.krw(p, eq)
    all_wins = {k: windows(ledger, *v) for k, v in VARIANTS.items()}
    if sys.argv[1:] == ["fetch"]:
        need = set()
        for name in plans:
            for wins in all_wins.values():
                need |= held_tickers(p, under[name], clock, wins)
        fetch(need, pd.Timestamp("2026-06-26T00:00:00Z"), CUTOFF)
        return
    tape = Tape()
    series = {"switch": paths["switch"], "base": paths["base"]}
    info = {}
    for name, (dec, tgt, _) in plans.items():
        for label, wins in all_wins.items():
            for cost in (0.0, 0.001):
                eq, invested = simulate(p, dec, tgt, under[name], wins, clock, tape, cost)
                key = f"{name}+{label}|{cost:g}"
                series[key] = prior.krw(p, eq)
                if cost == 0.001:
                    sel = [i for i, d in enumerate(p.days) if START < d <= LAST_US]
                    info[f"{name}+{label}"] = {
                        "매도 횟수(합친 창)": sum(1 for s, b, _ in wins if START < str(s.tz_convert(NY).date()) <= LAST_US),
                        "경고 일수": sum(len(d) for s, b, d in wins if START < str(s.tz_convert(NY).date()) <= LAST_US),
                        "현금 마감 일수": int(sum(1 for i in sel if invested[i] == 0)),
                        "거래일": len(sel)}
        wins = windows(ledger, *VARIANTS[MAIN], selected_only=True)
        eq, _ = simulate(p, dec, tgt, under[name], wins, clock, tape, 0.001)
        series[f"{name}+{MAIN}(겹침 제외)|0.001"] = prior.krw(p, eq)
        if name == "switch":                       # 사후 변형: 결과를 본 뒤 만든 것(보고서에 표시)
            mode = plans["switch"][2]
            weekly = []
            for sale, buy, d in all_wins[MAIN]:
                phase, i = clock.where(sale)
                if i is not None and mode[i if phase == "day" else max(i - 1, 0)] == "weekly":
                    weekly.append((sale, buy, d))
            eq, _ = simulate(p, dec, tgt, under[name], weekly, clock, tape, 0.001)
            series[f"switch+{MAIN}(7종목 구간만)|0.001"] = prior.krw(p, eq)
    july = pd.read_csv(prior.JULY, index_col="us_date")
    days = [d for d in p.days if d >= START]
    frame = pd.DataFrame({k: v.loc[days] for k, v in series.items()})
    for col in ("time", "koact", "krx_date"):
        frame[col] = july[col].reindex(days)
    frame.index.name = "us_date"
    frame.to_csv(OUT / "daily.csv", float_format="%.9f", lineterminator="\n")
    windows_ = {"7월 이후": (START, LAST_US), "3분기": (START, "2026-09-30"), "10월 이후": ("2026-09-30", LAST_US),
                "지표 공개 뒤(12/3~)": ("2026-12-02", LAST_US)}
    ends = pd.Series(days, index=pd.to_datetime(days)).groupby(pd.to_datetime(days).to_period("M")).last().tolist()
    months = {(b[:7] if b != LAST_US else b[:7] + "(1~7일)"): (a, b) for a, b in zip(ends[:-1], ends[1:])}
    cols = {k: frame[k] for k in frame.columns if k != "krx_date"}
    summary = {
        "windows": {k: prior.stats(cols, a, b) for k, (a, b) in windows_.items()},
        "months": {k: prior.stats(cols, a, b) for k, (a, b) in months.items()},
        "krx_dates": {k: [frame.at[a, "krx_date"], frame.at[b, "krx_date"]] for k, (a, b) in {**windows_, **months}.items()},
        "events": info, "price_source_counts": tape.used,
        "main_windows": [[str(s.tz_convert(NY)), str(b.tz_convert(NY)), d] for s, b, d in all_wins[MAIN]],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    show = ["switch", f"switch+{MAIN}|0.001", "base", f"base+{MAIN}|0.001", "time", "koact"]
    for block in ("windows", "months"):
        for k, v in summary[block].items():
            print(f"{k:14s}", " | ".join(f"{c.split('|')[0][:22]} {v[c]['ret']*100:+.2f}%({v[c]['mdd']*100:.1f})" for c in show))
    print(json.dumps({k: summary[k] for k in ("events", "price_source_counts")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
