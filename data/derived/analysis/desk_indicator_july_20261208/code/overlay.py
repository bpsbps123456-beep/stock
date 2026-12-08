"""데스크 전략 위에 트레이딩뷰 '경고·대피·재매수' 지표를 얹은 7월 이후 원화 비교(미국 6/30 종가 → 12/7 종가).

지표(soxl_escape_20261120/lines/soxl_lines.pine 기본값, 2026-11-22 확정, 근거 exit40_20261122):
  정규장 일봉 종가 < min(EMA10, EMA20)이면 다음 정규장 시가에 대피, 종가 > max(EMA10, EMA20)이면 다음 정규장 시가에 재매수.
  두 선 사이는 그대로. EMA는 연구 엔진(E.ema)과 같은 ewm(span, adjust=False), 첫 봉은 보유 상태에서 시작한다.
얹는 방식(이 연구의 정의):
  - 데스크 전략이 든 종목 중 지표가 '대피 중'인 종목의 자리는 달러 현금으로 둔다.
  - 데스크 결정일(주간 교체·SOXX 전환·월초 바구니)에는 목표 비중으로 맞추되 대피 중인 종목은 사지 않는다.
  - 결정일이 아닌 날에는 대피 신호면 그 종목을 전부 팔고, 재매수 신호면 데스크 전략의 지금 비중만큼(현금 한도) 다시 산다.
  - 편도 비용은 거래 금액에 매기고 자산 전체에 비례해 뺀다(기존 원장 krw10과 같은 방식). 원화는 KRW=X.
데스크 전략 자체(지표 없음)는 desk_etf_validation_20261121 원장(1/2~11/19)을 1e-6 안에서 다시 만들어야 실행된다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from desk import config as desk_config  # noqa: E402
from desk import strategies  # noqa: E402

LEDGER = ROOT / "data/derived/analysis/desk_etf_validation_20261121/results/daily.csv"
RESEARCH_CODE = ROOT / "data/derived/analysis/desk_etf_validation_20261121/code"
JULY = ROOT / "data/derived/analysis/desk_etf_july_20261208/daily.csv"
NOVEMBER = ROOT / "data/normalized/desk_finviz/2026-11.json"
ANCHOR = "2026-11-19"
START = "2026-06-30"
LAST_US = "2026-12-07"
FORWARD = "2026-11-20"           # 지표 기본값 확정(2026-11-22) 뒤 첫 세션 11/23의 직전 종가
FAST, SLOW = 10, 20


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def indicator_state(close: pd.Series) -> pd.Series:
    """Holding state after each daily close (True = 보유, False = 대피 중)."""
    c = close.dropna()
    if c.empty:
        return pd.Series(dtype=bool)
    a, b = ema(c, FAST).to_numpy(), ema(c, SLOW).to_numpy()
    low, high = np.minimum(a, b), np.maximum(a, b)
    v, state, out = c.to_numpy(float), True, []
    for j in range(len(v)):
        if state:
            if v[j] < low[j]:
                state = False
        elif v[j] > high[j]:
            state = True
        out.append(state)
    return pd.Series(out, index=c.index)


def fill_from_research(book, names) -> list[str]:
    """Yahoo가 이력을 잃은 종목(상장폐지된 TECH 등)은 재측정 원장이 쓴 고정 가격표(res60 연구 패널)로 채운다."""
    window = [d for d in book.days if "2026-01-02" <= d <= ANCHOR]
    missing = sorted(t for t in names if t not in book.cls.columns or book.cls[t].reindex(window).notna().mean() < 0.5)
    if not missing:
        return []
    sys.path.insert(0, str(RESEARCH_CODE))
    import v1121_ledgers as research  # noqa: E402  (finviz_trends·finviz_recipes 연구 패널)
    src = research.load("res60")
    for t in missing:
        assert t in src.loc, f"{t}: no price in the research panel either"
        j = src.loc[t]
        book.opn[t] = pd.Series(src.opn[:, j], index=src.days).reindex(book.days)
        book.cls[t] = pd.Series(src.close[:, j], index=src.days).reindex(book.days)
    return missing


class Panel:
    def __init__(self):
        led = pd.read_csv(LEDGER).query("rule == 'res60' and execution == 'timely'")
        self.switch_ledger = led.query("strategy == 'switch'").set_index("date")
        self.base_ledger = led.query("strategy == 'base'").set_index("date")
        names = set()
        for h in self.switch_ledger.holdings.dropna():
            names |= set(h.split("|"))
        book = strategies.load_book(extra=sorted(names | {"SOXX"}), through=LAST_US)
        assert book.days[-1] == LAST_US, book.days[-1]
        self.filled = fill_from_research(book, names - {"SOXX"})
        self.book = book
        self.path = strategies.run_model(book)
        assert self.path.days[0] == desk_config.MODEL_START and self.path.days[-1] == LAST_US
        self.days = self.path.days
        self.k0 = book.days.index(self.days[0])
        weekly = {book.ticker[k] for w in self.path.weights for k in w}
        self.tickers = sorted(weekly | names - {"SOXX"})
        self.col = {t: i for i, t in enumerate(self.tickers)}
        idx = book.days[self.k0 - 1:]
        self.opn = book.opn.reindex(columns=self.tickers).loc[idx].to_numpy(float)
        self.cls = book.cls.reindex(columns=self.tickers).loc[idx].to_numpy(float)
        self.fx = np.asarray(book.fx[self.k0 - 1:], float)       # row 0 = the session before MODEL_START
        soxx = book.cls["SOXX"].reindex(book.days).astype(float)
        on = (soxx >= soxx.rolling(100).mean()).shift(1)          # 직전 확정 종가로 그날 개장 결정
        self.gate = on.loc[self.days].astype(bool).to_numpy()
        ref = self.switch_ledger.gate_on.astype(bool).reindex(self.days).dropna()
        assert (pd.Series(self.gate, index=self.days).loc[ref.index] == ref).all(), "SOXX gate differs from the ledger"
        self.state = self._states()

    def _states(self) -> np.ndarray:
        """state[i, j] = 지표 보유 상태 after the close of row i (row 0 = day before MODEL_START)."""
        idx = self.book.days[self.k0 - 1:]
        out = np.ones((len(idx), len(self.tickers)), bool)
        for t, j in self.col.items():
            s = indicator_state(self.book.cls[t].astype(float)) if t in self.book.cls else pd.Series(dtype=bool)
            if not s.empty:
                full = s.reindex(self.book.days).ffill().fillna(True).astype(bool)
                out[:, j] = full.loc[idx].to_numpy()
        return out

    def vec(self, weights: dict) -> np.ndarray:
        v = np.zeros(len(self.tickers))
        for t, w in weights.items():
            v[self.col[t]] += w
        return v

    def weekly_target(self, i: int) -> np.ndarray:
        return self.vec({self.book.ticker[k]: w for k, w in self.path.weights[i].items()})

    def baskets(self) -> dict:
        """Month -> (first session, names) from the ledger's FINVIZ-mode holdings; December keeps November (no list)."""
        led = self.switch_ledger
        off = led[~led.gate_on.astype(bool)]
        found = {}
        for day, h in off.holdings.items():
            names = tuple(sorted(h.split("|"))) if isinstance(h, str) and h else ()
            found.setdefault(day[:7], set()).add(names)
        out = {}
        for month, sets in found.items():
            assert len(sets) == 1, (month, sets)
            first = next(d for d in self.days if d[:7] == month)
            out[month] = (first, list(next(iter(sets))))
        nov = json.loads(NOVEMBER.read_text(encoding="utf-8"))
        assert set(out["2026-11"][1]) == set(nov["symbols"]) and out["2026-11"][0] == nov["effective_date"]
        return out

    def switch_plan(self):
        """(decision flags, targets) of the §3.1 switch at each open; mode = weekly or finviz."""
        baskets = self.baskets()
        n = len(self.days)
        dec, tgt, mode = np.zeros(n, bool), np.zeros((n, len(self.tickers))), []
        for i, day in enumerate(self.days):
            weekly_on = bool(self.gate[i])
            mode.append("weekly" if weekly_on else "finviz")
            changed = i == 0 or weekly_on != bool(self.gate[i - 1])
            if weekly_on:
                if changed or day in self.path.rebalances:
                    dec[i], tgt[i] = True, self.weekly_target(i)
                continue
            month = day[:7]
            if month not in baskets:
                assert month == "2026-12" and not changed, f"no FINVIZ basket for {day}"
                continue                                      # 12월: 명단 없음 → 보류(11월 바구니 유지)
            first, names = baskets[month]
            if not (changed or day == first):
                continue
            r = i + 1                                        # row in opn/cls (row 0 = previous session)
            k_first = self.days.index(first) + 1
            cols = [self.col[t] for t in names]
            value = self.opn[r, cols] / self.opn[k_first, cols]
            assert np.isfinite(value).all() and (value > 0).all(), (day, names)
            dec[i], tgt[i] = True, self.vec(dict(zip(names, value / (value.sum() + 7 - len(names)))))
        return dec, tgt, mode

    def weekly_plan(self):
        n = len(self.days)
        dec, tgt = np.zeros(n, bool), np.zeros((n, len(self.tickers)))
        for i, day in enumerate(self.days):
            if i == 0 or day in self.path.rebalances:
                dec[i], tgt[i] = True, self.weekly_target(i)
        return dec, tgt, ["weekly"] * n


def simulate(p: Panel, dec, tgt, cost, mask=None, under=None):
    """USD close equity, post-trade weights at each open, and event counts. mask[i] = 보유 허용 종목(그날 개장 판단)."""
    n, m = len(p.days), len(p.tickers)
    h, cash = np.zeros(m), 1.0
    equity, weights, sells, buys = np.zeros(n), np.zeros((n, m)), np.zeros(n, int), np.zeros(n, int)
    for i in range(n):
        r = i + 1
        if i > 0:
            o0, o1 = p.opn[r - 1], p.opn[r]
            ret = np.where(np.isfinite(o0) & np.isfinite(o1) & (o0 > 0), o1 / np.where(o0 > 0, o0, 1) - 1, 0.0)
            h = h * (1 + ret)
        e = h.sum() + cash
        ok = np.ones(m, bool) if mask is None else mask[i]
        traded = 0.0
        if dec[i]:
            new = tgt[i] * e * ok
            traded = np.abs(new - h).sum()
            h, cash = new, e - new.sum()
        elif mask is not None:
            out = (h > 0) & ~ok
            if out.any():
                traded += h[out].sum()
                cash += h[out].sum()
                h[out] = 0.0
                sells[i] = int(out.sum())
            want = (under[i] > 0) & ok & (h == 0)
            for j in np.flatnonzero(want):
                amount = min(cash, under[i, j] * e)
                if amount > 1e-12:
                    h[j] += amount
                    cash -= amount
                    traded += amount
                    buys[i] += 1
        if traded:
            f = 1 - cost * traded / e
            h, cash = h * f, cash * f
        e = h.sum() + cash
        weights[i] = h / e
        o, c = p.opn[r], p.cls[r]
        intraday = np.where(np.isfinite(o) & np.isfinite(c) & (o > 0), c / np.where(o > 0, o, 1) - 1, 0.0)
        equity[i] = (h * (1 + intraday)).sum() + cash
    return equity, weights, sells, buys


def krw(p: Panel, equity) -> pd.Series:
    return pd.Series(equity * p.fx[1:] / p.fx[0], index=p.days)


def mu_check(p: Panel):
    """Single-stock sanity check against exit40 (MU 2026, 1/2~11/20 slow line +184.9%, hold +107.4%, 10bp)."""
    book = p.book
    o = book.opn["MU"].astype(float)
    c = book.cls["MU"].astype(float)
    st = indicator_state(c).reindex(book.days).ffill()
    days = [d for d in book.days if "2026-01-02" <= d <= "2026-11-20"]
    value, pos = 1.0, True
    prev = None
    for d in days:
        k = book.days.index(d)
        want = bool(st.iat[k - 1])
        if prev is not None and pos:
            value *= o.iat[k] / c.iat[k - 1]
        if want != pos:
            value *= 1 - 0.001
            pos = want
        if pos:
            value *= c.iat[k] / o.iat[k]
        prev = d
    hold = c.loc["2026-11-20"] / o.loc["2026-01-02"] - 1
    return {"MU 느린 선 2026(1/2 시가→11/20)": value - 1, "MU 보유": float(hold)}


def stats(series: dict, a: str, b: str) -> dict:
    out = {}
    for name, s in series.items():
        sub = s.loc[a:b].astype(float)
        out[name] = {"ret": float(sub.iat[-1] / sub.iat[0] - 1), "mdd": float((sub / sub.cummax() - 1).min())}
    return out


def main():
    p = Panel()
    checks = {"MU 점검(연구 +184.9%·보유 +107.4%)": mu_check(p), "연구 패널로 채운 종목": p.filled}
    plans = {"switch": p.switch_plan(), "base": p.weekly_plan()}
    series, events, exposure = {}, {}, {}
    for name, (dec, tgt, mode) in plans.items():
        for cost in (0.0, 0.001, 0.0025):
            eq, w, _, _ = simulate(p, dec, tgt, cost)
            series[f"{name}|{cost:g}"] = krw(p, eq)
            if cost == 0.001:
                under = w
        ledger = p.switch_ledger if name == "switch" else p.base_ledger
        days = [d for d in p.days if d <= ANCHOR]
        mine = series[f"{name}|0.001"].loc[days]
        theirs = ledger.krw10.loc[days]
        err = float((mine / mine.iat[0] - theirs / theirs.iat[0]).abs().max())
        checks[f"{name} 지표 없음 원장 재현 최대 오차(1/2~11/19)"] = err
        assert err < 1e-4, (name, err)
        weekly_rows = np.array([m == "weekly" for m in mode])
        for label, lag, only_weekly in [("ind", 0, False), ("ind_lag1", 1, False), ("ind_weekly_only", 0, True)]:
            if name == "base" and only_weekly:
                continue
            rows = np.arange(len(p.days)) + 1 - 1 - lag      # state after the close of the session before the open
            mask = p.state[np.maximum(rows, 0)]
            if only_weekly:
                mask = np.where(weekly_rows[:, None], mask, True)
            for cost in (0.0, 0.001, 0.0025):
                if label != "ind" and cost != 0.001:
                    continue
                eq, w, sells, buys = simulate(p, dec, tgt, cost, mask=mask, under=under)
                key = f"{name}+{label}|{cost:g}"
                series[key] = krw(p, eq)
                if cost == 0.001:
                    sel = [i for i, d in enumerate(p.days) if START < d <= LAST_US]
                    events[f"{name}+{label}"] = {"대피 매도(종목·날)": int(sells[sel].sum()), "재매수(종목·날)": int(buys[sel].sum())}
                    exposure[f"{name}+{label}"] = float(w[sel].sum(axis=1).mean())
                    if label == "ind":
                        monthly = pd.Series(sells[sel], index=[p.days[i][:7] for i in sel]).groupby(level=0).sum()
                        events[f"{name}+{label}"]["월별 대피 매도"] = {k: int(v) for k, v in monthly.items()}
        sel = [i for i, d in enumerate(p.days) if START < d <= LAST_US]
        exposure[name] = float(under[sel].sum(axis=1).mean())
    july = pd.read_csv(JULY, index_col="us_date")
    days = [d for d in p.days if d >= START]
    for name, col in [("switch|0.001", "switch"), ("base|0.001", "base")]:
        a = series[name].loc[days] / series[name].at[START]
        b = july[col].loc[days] / july.at[START, col]
        checks[f"{col} 7월 원장(12/7까지) 대비 최대 오차"] = float((a - b).abs().max())
    frame = pd.DataFrame({k: v.loc[days] for k, v in series.items()})
    for col in ("time", "koact", "krx_date"):
        frame[col] = july[col].reindex(days)
    frame.index.name = "us_date"
    frame.to_csv(OUT / "daily.csv", float_format="%.9f", lineterminator="\n")
    main_cols = {"전환": "switch|0.001", "전환+지표": "switch+ind|0.001", "7종목": "base|0.001", "7종목+지표": "base+ind|0.001"}
    pick = {k: frame[v] for k, v in main_cols.items()}
    pick.update(TIME=frame["time"], KoAct=frame["koact"])
    windows = {"7월 이후": (START, LAST_US), "3분기": (START, "2026-09-30"), "10월 이후": ("2026-09-30", LAST_US),
               "지표 확정 뒤(11/23~)": (FORWARD, LAST_US)}
    ends = pd.Series(days, index=pd.to_datetime(days)).groupby(pd.to_datetime(days).to_period("M")).last().tolist()
    months = {(b[:7] if b != LAST_US else b[:7] + "(1~7일)"): (a, b) for a, b in zip(ends[:-1], ends[1:])}
    all_cols = {k: frame[k] for k in frame.columns if k not in ("krx_date",)}
    summary = {
        "windows": {k: stats(pick, a, b) for k, (a, b) in windows.items()},
        "months": {k: stats(pick, a, b) for k, (a, b) in months.items()},
        "variants": {k: stats(all_cols, a, b) for k, (a, b) in windows.items()},
        "krx_dates": {k: [frame.at[a, "krx_date"], frame.at[b, "krx_date"]] for k, (a, b) in {**windows, **months}.items()},
        "events": events, "exposure": exposure, "checks": checks,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    cols = list(pick)
    for block in ("windows", "months"):
        for k, v in summary[block].items():
            print(f"{k:16s}", summary["krx_dates"][k], " | ".join(f"{c} {v[c]['ret']*100:+.2f}% ({v[c]['mdd']*100:.1f})" for c in cols))
    print(json.dumps({k: summary[k] for k in ("events", "exposure", "checks")}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
