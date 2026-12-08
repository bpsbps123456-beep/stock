"""7월 이후 §3.1 전환 전략·주간 모델·두 ETF 원화 비교(미국 2026-06-30 종가 → 마지막 완료 세션).

- 11/19까지: desk_etf_validation_20261121 원장(60일 잔차 주간 규칙 res60)을 그대로 쓴다.
- 11/20~12/7: 결정이 없는 보유 구간이다. SOXX가 계속 100일선 아래라(검사) 대피 대안은 11월 월초
  바구니·달러 현금·SOXX를 그대로 든다. 12월 월초 FINVIZ 명단은 데스크 서버가 꺼져 있어 잠기지 않았고,
  데스크 규칙(§3.1 '명단이 없으면 매수·매도 보류', finviz_switch.decision의 blocked)대로 11월 바구니를 유지한다.
- 주간 모델만은 데스크 run_model 경로(11/23·11/30·12/7 정기 교체)에 같은 편도 비용을 회전율로 뺀다.
- ETF는 미국 날짜 t를 그다음 KRX 종가와 맞춘다(docs/desk_system.md §4).
새 탐색은 없다. 이미 고정된 대안 6개 × 체결 2가지 × 비용 3단계를 다시 잰다.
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
from desk import strategies  # noqa: E402
from gbrc.etf.prices import load_close_history  # noqa: E402

SOURCE = ROOT / "data/derived/analysis/desk_etf_validation_20261121/results"
CODEX = ROOT / "data/derived/analysis/desk_etf_october_20261204/daily.csv"
ANCHOR = "2026-11-19"
START = "2026-06-30"
LAST_US = "2026-12-07"
LAST_KRX = "2026-12-08"
ETFS = {"time": "456600.KS", "koact": "0015B0.KS"}
STRATS = ["switch", "base", "exit", "trend", "soxx", "original"]
FINVIZ = ("switch", "trend", "original")
COST = {"krw": 0.0, "krw10": 0.001, "krw25": 0.0025}
BASKETS = {"switch": ROOT / "data/normalized/desk_finviz/2026-11.json",
           "trend": ROOT / "data/normalized/desk_finviz/sma30_40_175/2026-11.json"}
LABEL = {"switch": "§3.1 전환(현행)", "base": "주간 모델만", "exit": "대피 때 달러 현금",
         "trend": "§3.2 30·40·175", "soxx": "대피 때 SOXX", "original": "원본 FINVIZ 전환",
         "time": "TIME", "koact": "KoAct"}


def load_ledger():
    data = pd.read_csv(SOURCE / "daily.csv").query("rule == 'res60'")
    return {key: frame.set_index("date") for key, frame in data.groupby(["execution", "strategy"])}


def held(frame, day=ANCHOR):
    value = frame.at[day, "holdings"]
    return [] if not isinstance(value, str) or not value else value.split("|")


def load_book(led):
    names = set()
    for (execution, name), frame in led.items():
        if execution in ("timely", "lag1"):
            names |= set(held(frame))
    book = strategies.load_book(extra=sorted(names | {"SOXX"}), through=LAST_US)
    assert book.days[-1] == LAST_US, book.days[-1]
    return book


def gate_check(book):
    """Every auction from 11/20 to LAST_US (and the one-day-late variant) reads a SOXX close under its 100-day mean."""
    soxx = book.cls["SOXX"].reindex(book.days).astype(float)
    sma = soxx.rolling(100).mean()
    k = {day: i for i, day in enumerate(book.days)}
    for day in (d for d in book.days if ANCHOR < d <= LAST_US):
        for lag in (0, 1):
            j = k[day] - 1 - lag
            assert soxx.iat[j] < sma.iat[j], (day, lag, soxx.iat[j], sma.iat[j])
    return soxx, sma


def basket_ratio(book, frame, strat):
    """KRW value of the November basket held since its month-first auction, 1/7 a slot, empty slots USD cash."""
    names = held(frame)
    november = frame.loc["2026-11-01":ANCHOR]
    entry = november.index[november.turn > 0][0]
    assert (november.loc[entry:, "holdings"] == frame.at[ANCHOR, "holdings"]).all()
    assert (november.loc[entry:, "turn"].iloc[1:] == 0).all()
    if strat in BASKETS:
        basket = json.loads(BASKETS[strat].read_text(encoding="utf-8"))
        assert set(basket["symbols"]) == set(names) and basket["cash_slots"] == 7 - len(names)
    opens = book.opn.loc[entry, names].astype(float)
    closes = book.cls.loc[entry:LAST_US, names].astype(float)
    assert (opens > 0).all() and np.isfinite(closes.to_numpy()).all() and (closes.to_numpy() > 0).all()
    fx = pd.Series(book.fx, index=book.days).loc[closes.index]
    value = ((closes / opens).sum(axis=1) + 7 - len(names)) / 7 * fx
    return entry, value


def weekly(book):
    """Desk run_model KRW close index (no cost) and the one-way turnover of each weekly rebalance."""
    path = strategies.run_model(book)
    index = pd.Series(strategies.model_index(book, path) / 100, index=path.days)
    turn = {}
    for day in path.rebalances:
        k = path.days.index(day)
        if k == 0:
            continue
        before = path.weights[k - 1]
        pre, _ = strategies._drift(before, strategies._open_returns(book, before, book.days.index(day)))
        post = path.weights[k]
        turn[day] = sum(abs(post.get(x, 0.0) - pre.get(x, 0.0)) for x in set(pre) | set(post))
    return index, pd.Series(turn, dtype=float)


def extend(book, led):
    """{execution: {strategy: {cost column: KRW NAV}}} from the validated ledger plus the hold extension."""
    fx = pd.Series(book.fx, index=book.days)
    tail = [d for d in book.days if ANCHOR < d <= LAST_US]
    soxx = book.cls["SOXX"].reindex(book.days).astype(float)
    model, turn = weekly(book)
    checks, out = {}, {}
    for execution in ("timely", "lag1"):
        out[execution] = {}
        for strat in STRATS:
            frame = led[(execution, strat)]
            assert frame.index[-1] == ANCHOR and bool(frame.at[ANCHOR, "gate_on"]) is (strat == "base")
            if strat in FINVIZ:
                entry, value = basket_ratio(book, frame, strat)
                ratio = value / value.at[ANCHOR]
                ledger = frame.krw.loc[entry:ANCHOR] / frame.krw.at[ANCHOR]
                checks[f"{execution}/{strat} 11월 바구니 재현 최대 오차"] = float((ratio.loc[entry:ANCHOR] - ledger).abs().max())
                checks[f"{execution}/{strat} 진입일"] = entry
            elif strat == "exit":
                assert held(frame) == []
                ratio = fx / fx.at[ANCHOR]
                since = frame.index[frame.index >= "2026-10-14"]
                checks[f"{execution}/exit 달러 현금 재현 최대 오차"] = float(
                    (frame.krw.loc[since] / frame.krw.at[ANCHOR] - ratio.loc[since]).abs().max())
            elif strat == "soxx":
                assert held(frame) == ["SOXX"]
                ratio = soxx / soxx.at[ANCHOR] * fx / fx.at[ANCHOR]
                since = frame.index[frame.index >= "2026-10-14"]
                checks[f"{execution}/soxx SOXX 재현 최대 오차"] = float(
                    (frame.krw.loc[since] / frame.krw.at[ANCHOR] - ratio.loc[since]).abs().max())
            out[execution][strat] = {}
            for col, cost in COST.items():
                if strat == "base":
                    factor = pd.Series(1.0, index=model.index)
                    for day, t in turn.items():
                        factor.loc[day:] *= 1 - cost * t
                    ratio = model * factor / (model.at[ANCHOR] * factor.at[ANCHOR])
                tail_values = frame.at[ANCHOR, col] * ratio.loc[tail]
                out[execution][strat][col] = pd.concat([frame[col], tail_values])
    # The desk engine (no dividends) against the research base ledger over the comparison window.
    base = led[("timely", "base")]
    days = base.loc[START:ANCHOR].index
    factor = pd.Series(1.0, index=model.index)
    for day, t in turn.items():
        factor.loc[day:] *= 1 - COST["krw10"] * t
    mine = (model * factor).loc[days] / (model * factor).at[START]
    theirs = base.krw10.loc[days] / base.krw10.at[START]
    checks["주간 모델 데스크 엔진 대 원장 6/30~11/19 최대 오차"] = float((mine - theirs).abs().max())
    checks["주간 모델 데스크 엔진 대 원장 6/30~11/19 끝 오차"] = float(mine.iat[-1] - theirs.iat[-1])
    rebal = [d for d in turn.index if START < d <= ANCHOR]
    checks["주간 교체 회전율 원장 대비 최대 차"] = float((turn.loc[rebal] - base.turn.loc[rebal]).abs().max())
    checks["확장 구간 주간 교체일"] = [d for d in turn.index if ANCHOR < d <= LAST_US]
    checks["확장 구간 주간 회전율"] = [round(float(turn.at[d]), 4) for d in turn.index if ANCHOR < d <= LAST_US]
    return out, checks


def etf_closes():
    prices = load_close_history(list(ETFS.values()), "2026-06-20", "2026-12-09")
    krx = pd.DataFrame({key: prices[ticker] for key, ticker in ETFS.items()}).dropna()
    krx.index = pd.DatetimeIndex(krx.index).strftime("%Y-%m-%d")
    assert krx.index[-1] == LAST_KRX, krx.index[-1]
    old = pd.read_csv(SOURCE / "issuer_closes.csv", index_col="krx_date")
    common = old.index.intersection(krx.index)
    np.testing.assert_allclose(krx.loc[common, old.columns], old.loc[common], rtol=0, atol=0)
    codex = pd.read_csv(CODEX).set_index("krx_date")[["time", "koact"]]
    codex = codex[~codex.index.duplicated()]
    common2 = codex.index.intersection(krx.index)
    np.testing.assert_allclose(krx.loc[common2, codex.columns], codex.loc[common2], rtol=0, atol=0)
    return krx, {"운용사 종가 원장 대조 일수": len(common), "12/4 Codex 원장 대조 일수": len(common2)}


def build():
    led = load_ledger()
    book = load_book(led)
    soxx, sma = gate_check(book)
    paths, checks = extend(book, led)
    days = [d for d in book.days if START <= d <= LAST_US]
    nav = pd.DataFrame(index=pd.Index(days, name="us_date"))
    for strat in STRATS:
        nav[strat] = paths["timely"][strat]["krw10"].reindex(days)
        nav[f"{strat}_lag1"] = paths["lag1"][strat]["krw10"].reindex(days)
        nav[f"{strat}_0bp"] = paths["timely"][strat]["krw"].reindex(days)
        nav[f"{strat}_25bp"] = paths["timely"][strat]["krw25"].reindex(days)
    assert np.isfinite(nav.to_numpy(float)).all()
    krx, etf_checks = etf_closes()
    checks.update(etf_checks)
    pos = krx.index.searchsorted(nav.index, side="right")
    assert (pos < len(krx)).all()
    nav["krx_date"] = krx.index[pos]
    for key in ETFS:
        nav[key] = krx[key].to_numpy()[pos]
    nav["soxx_close"] = soxx.reindex(days)
    nav["soxx_sma100"] = sma.reindex(days)
    nav["status"] = np.where(nav.index > ANCHOR, np.where(nav.index >= "2026-12-01", "hold_november_no_december_list",
                                                          "hold_extension"), "validated_ledger")
    return nav, checks


def stats(nav, a, b, cols):
    sub = nav.loc[a:b, cols].astype(float)
    return {c: {"ret": float(sub[c].iat[-1] / sub[c].iat[0] - 1), "mdd": float((sub[c] / sub[c].cummax() - 1).min())}
            for c in cols}


def month_ends(days):
    s = pd.Series(days, index=pd.to_datetime(days))
    ends = s.groupby(s.index.to_period("M")).last().tolist()
    return [d for d in ends if d >= "2026-05-01"]


def summarize(nav):
    main = ["switch", "base", "exit", "trend", "time", "koact"]
    days = list(nav.index)
    ends = month_ends(days)                       # 5/29 lies before START; June uses the validated ledger below
    windows = {"7월 이후(6/30→12/7)": (START, LAST_US), "3분기(6/30→9/30)": (START, "2026-09-30"),
               "10월 이후(9/30→12/7)": ("2026-09-30", LAST_US), "10/13 대피 이후(10/12→12/7)": ("2026-10-12", LAST_US),
               "채택 뒤 전방(11/19→12/7)": (ANCHOR, LAST_US)}
    months = {}
    for a, b in zip(ends[:-1], ends[1:]):
        if a >= START:
            months[b[:7] if b != LAST_US else f"{b[:7]}(1~7일)"] = (a, b)
    out = {"windows": {}, "months": {}, "krx_dates": {}}
    for name, (a, b) in {**windows}.items():
        out["windows"][name] = stats(nav, a, b, main)
        out["krx_dates"][name] = [nav.at[a, "krx_date"], nav.at[b, "krx_date"]]
    for name, (a, b) in months.items():
        out["months"][name] = stats(nav, a, b, main)
        out["krx_dates"][name] = [nav.at[a, "krx_date"], nav.at[b, "krx_date"]]
    sens = ["switch", "switch_lag1", "switch_0bp", "switch_25bp", "base", "base_0bp", "base_25bp", "trend", "trend_lag1",
            "exit", "exit_lag1"]
    out["sensitivity"] = {name: stats(nav, a, b, sens) for name, (a, b) in
                          {"7월 이후": (START, LAST_US), "10월 이후": ("2026-09-30", LAST_US)}.items()}
    return out


def episodes(nav):
    """Episodes 2~4 closed (validated file); episode 5 re-marked through LAST_US against the weekly model."""
    data = pd.read_csv(SOURCE / "episodes.csv").query("rule == 'res60' and execution == 'timely' and series == 'krw10'")
    rows = []
    for _, r in data[data.episode.between(2, 4)].iterrows():
        rows.append(dict(episode=int(r.episode), strategy=r.strategy, exit_open=r.exit_open, end_close=r.end_close,
                         sessions_off=int(r.sessions_off), status="closed", strategy_return=r.strategy_return,
                         base_return=r.base_return, relative=r.relative))
    five = data[data.episode == 5]
    exit_open = five.exit_open.iat[0]
    start = nav.index[nav.index.get_loc(exit_open) - 1]
    off = int(((nav.index >= exit_open) & (nav.index <= LAST_US)).sum())
    base = nav.at[LAST_US, "base"] / nav.at[start, "base"] - 1
    base_at_anchor = nav.at[ANCHOR, "base"] / nav.at[start, "base"] - 1
    for strat in ["switch", "exit", "trend", "soxx", "original"]:
        ret = nav.at[LAST_US, strat] / nav.at[start, strat] - 1
        at_anchor = nav.at[ANCHOR, strat] / nav.at[start, strat] - 1
        ref = five.set_index("strategy").loc[strat]
        np.testing.assert_allclose([at_anchor, base_at_anchor], [ref.strategy_return, ref.base_return], atol=1e-9)
        rows.append(dict(episode=5, strategy=strat, exit_open=exit_open, end_close=LAST_US, sessions_off=off,
                         status="open", strategy_return=ret, base_return=base, relative=(1 + ret) / (1 + base) - 1))
    frame = pd.DataFrame(rows)
    total = frame.assign(g=1 + frame.relative).groupby(["strategy", "status"]).g.prod() - 1
    return frame, total


def rolling(nav, ledger_june):
    """Each month use the alternative (of six) with the best previous-month KRW 10bp return; no switching cost."""
    days = list(nav.index)
    ends = [e for e in month_ends(days) if e >= START]
    edges = [*ends, LAST_US] if ends[-1] != LAST_US else ends
    prev = ledger_june
    picks, chain, fixed = [], 1.0, {"switch": 1.0, "base": 1.0}
    for a, b in zip(edges[:-1], edges[1:]):
        pick = max(prev, key=prev.get)
        rets = {s: nav.at[b, s] / nav.at[a, s] - 1 for s in STRATS}
        chain *= 1 + rets[pick]
        for s in fixed:
            fixed[s] *= 1 + rets[s]
        picks.append({"month": b[:7], "pick": pick, "pick_return": rets[pick]})
        prev = rets
    return {"chain": chain - 1, "fixed_switch": fixed["switch"] - 1, "fixed_base": fixed["base"] - 1, "picks": picks}


def main():
    nav, checks = build()
    nav.to_csv(OUT / "daily.csv", float_format="%.9f", lineterminator="\n")
    led = load_ledger()
    june = {s: led[("timely", s)].krw10.at[START] / led[("timely", s)].krw10.at["2026-05-29"] - 1 for s in STRATS}
    summary = summarize(nav)
    frame, total = episodes(nav)
    frame.to_csv(OUT / "episodes.csv", index=False, float_format="%.9f", lineterminator="\n")
    summary["episodes_total"] = {f"{s}/{st}": float(v) for (s, st), v in total.items()}
    summary["rolling"] = rolling(nav, june)
    summary["checks"] = checks
    summary["soxx_last"] = {"close": float(nav.at[LAST_US, "soxx_close"]), "sma100": float(nav.at[LAST_US, "soxx_sma100"])}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for name, block in [*summary["windows"].items(), *summary["months"].items()]:
        print(name, summary["krx_dates"][name], {k: f"{v['ret']*100:+.2f}% / {v['mdd']*100:.1f}%" for k, v in block.items()})
    print(json.dumps({k: summary[k] for k in ("episodes_total", "rolling", "checks", "soxx_last", "sensitivity")},
                     ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
