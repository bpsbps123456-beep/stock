"""성격 다이얼(시즌 계기판 §11.2)의 매매 횟수·비용·종목 수 점검 (2026-12-08).

사용자 질문: "모멘텀 성적이 0보다 크면 현행 7종목(AMD 등), 작으면 최하위 7종목(NVDA 등)을 사는 거면
7종목 전체를 자주 사고팔아야 할 텐데, 종목 수를 줄이는 게 낫지 않나? 수익 차이가 크면 아니겠지만."

1) 다이얼이 2026에 몇 번 갈아탔나, 주문(종목별 매수·매도·비중 조정)이 몇 건인가.
2) 계기판 성적(desk/season.chain)은 비용 0이다. 편도 0.10·0.25%를 빼면 얼마인가.
3) 두 바구니를 3·5종목으로 줄이면(다이얼 선택 규칙은 그대로) 수익·주문 수가 어떻게 바뀌나.

가격: core_swing_20261208 core_topn 엔진의 얼린 스냅샷(12/7 종가까지, 12/7 뒤 TIME PDF 제외 —
rank_tilt_20261208/code/run.py와 같은 로딩). 데스크 코드는 고치지 않고, 연구 프로세스 안에서만
config.RULE·season.REV_N을 잠시 바꾸고 되돌린다. 결과: ../results/summary.json
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(HERE)
OUT = os.path.join(STUDY, "results")
RT_PATH = os.path.join(STUDY, "..", "rank_tilt_20261208", "code", "run.py")
_spec = importlib.util.spec_from_file_location("rt_run", RT_PATH)
RT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RT)
E, S = RT.E, RT.S
from desk import config, season  # noqa: E402

COSTS = {"0bp": 0.0, "10bp": 0.001, "25bp": 0.0025}
WINDOWS = {"Y26": ("2026-01-02", "2026-12-07"), "H1": ("2026-01-02", "2026-06-30"),
           "H2": ("2026-07-01", "2026-12-07"), "Q": ("2026-09-08", "2026-12-07"),
           "NOV": ("2026-11-01", "2026-12-07"), "PAPER": ("2026-11-20", "2026-12-07")}
NS = (1, 2, 3, 4, 5, 6, 7)
ORDER_EPS = 0.005  # 비중이 0.5%p 넘게 바뀐 종목을 주문 1건으로 센다


@contextlib.contextmanager
def basket_size(n):
    saved_rule, saved_rev = dict(config.RULE), season.REV_N
    config.RULE.update(n=n, buffer=int(round(5 * n / 7)), stock_cap=max(0.25, 1.0 / n))
    season.REV_N = n
    try:
        yield
    finally:
        config.RULE.clear()
        config.RULE.update(saved_rule)
        season.REV_N = saved_rev
    assert config.RULE["n"] == 7 and config.RULE["stock_cap"] == 0.25 and season.REV_N == 7


def simulate(book, days, picks, mom_w, rev_w, cost):
    """Hold picks[j]'s basket weights; trade only when the basket's after-open weights differ from the
    drifted book (its own weekly rebalance or a dial switch). Same drift/marking as run_model."""
    k0 = book.days.index(days[0])
    v, w = 1.0, {}
    close, orders, turn = [], [], []
    for j, day in enumerate(days):
        k = k0 + j
        if j > 0:
            w, gross = S._drift(w, S._open_returns(book, w, k))
            v *= 1 + gross
        tgt = mom_w[j] if picks[j] == "MOM" else rev_w[j]
        keys = set(w) | set(tgt)
        tr = sum(abs(tgt.get(x, 0.0) - w.get(x, 0.0)) for x in keys)
        n_ord = 0
        if tr > 1e-9:
            n_ord = sum(abs(tgt.get(x, 0.0) - w.get(x, 0.0)) > ORDER_EPS for x in keys)
            v *= 1 - cost * tr
            w = dict(tgt)
        orders.append(n_ord)
        turn.append(tr if tr > 1e-9 else 0.0)
        close.append(v * (1 + S._drift(w, S._intraday(book, w, k))[1]))
    return np.array(close), np.array(orders), np.array(turn)


def window(days, close, name):
    a, b = WINDOWS[name]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    i0, i1 = idx[0], idx[-1]
    start = 1.0 if i0 == 0 else close[i0 - 1]
    c = np.r_[start, close[i0:i1 + 1]]
    return {"ret": float(c[-1] / c[0] - 1), "mdd": float((c / np.maximum.accumulate(c) - 1).min())}


def robust(days, closes):
    """Weekly (ISO week) excess of each N vs N7 for dial/MOM/REV: excess, t, win share, without best 3 weeks."""
    out = {}
    wk_end = [j for j in range(len(days)) if j == len(days) - 1 or S.iso_week(days[j + 1]) != S.iso_week(days[j])]
    for fam in ("dial", "MOM", "REV"):
        ref = closes[f"{fam}_N7"]
        for n in NS:
            if n == 7:
                continue
            c = closes[f"{fam}_N{n}"]
            for wname in ("Y26", "H2"):
                a, b = WINDOWS[wname]
                ends = [j for j in wk_end if a <= days[j] <= b]
                first = next(j for j, d in enumerate(days) if d >= a)
                starts = [first - 1] + ends[:-1]
                def r(x, i, j):
                    return x[j] / (1.0 if i < 0 else x[i]) - 1
                rv = np.array([r(c, i, j) for i, j in zip(starts, ends)])
                rb = np.array([r(ref, i, j) for i, j in zip(starts, ends)])
                d = rv - rb
                top3 = np.argsort(-d)[:3]
                rv3 = rv.copy(); rv3[top3] = rb[top3]
                out[f"{fam}_N{n}_{wname}"] = {
                    "excess": float(np.prod(1 + rv) - np.prod(1 + rb)),
                    "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))),
                    "win_share": float((d > 0).mean()), "weeks": len(d),
                    "excess_without_top3": float(np.prod(1 + rv3) - np.prod(1 + rb)),
                    "top3_weeks": [days[starts[i] + 1] for i in top3]}
    return out


def main():
    book = RT.load_book()
    base_path = S.run_model(book)
    days = base_path.days
    res7 = season.compute(book, base_path)
    picks = [season.choose(x) for x in season.known_ic(np.r_[res7["ic"], np.nan], season.DIAL["h"], season.DIAL["K"])][:len(days)]
    assert [s["date"] for s in res7["switches"]] == [days[j] for j in range(1, len(days)) if picks[j] != picks[j - 1]]
    rankings = [S.momentum_ranking(book, book.days.index(days[0]) + j, d)[1] for j, d in enumerate(days)]

    out = {"days": [days[0], days[-1]], "sessions": len(days), "switches": res7["switches"],
           "n_switches_2026": len(res7["switches"]), "order_eps": ORDER_EPS, "variants": {}}
    closes = {}
    for n in NS:
        with basket_size(n):
            path = S.run_model(book) if n != 7 else base_path
            _, _, rev_w = season.rev_path(book, days, rankings)
        mom_w = path.weights
        for label, pk in (("dial", picks), ("MOM", ["MOM"] * len(days)), ("REV", ["REV"] * len(days))):
            rec = {}
            for tag, c in COSTS.items():
                close, orders, turn = simulate(book, days, pk, mom_w, rev_w, c)
                rec[tag] = {w: window(days, close, w) for w in WINDOWS}
                closes.setdefault(tag, {})[f"{label}_N{n}"] = close
                if tag == "0bp":
                    rec["orders_2026"] = int(orders.sum())
                    rec["trade_days_2026"] = int((turn > 0).sum())
                    rec["turnover_2026"] = float(turn.sum())
                    rec["avg_invested"] = float(np.mean([sum((mom_w[j] if pk[j] == "MOM" else rev_w[j]).values())
                                                          for j in range(len(days))]))
                    if label == "dial" and n == 7:
                        ref = season.chain(picks, res7["opn"], res7["cls"])
                        out["reproduce_desk_chain_max_abs"] = float(np.max(np.abs(close - ref)))
                        sw_days = {s["date"] for s in res7["switches"]}
                        out["switch_day_turnover"] = {days[j]: float(turn[j]) for j in range(len(days)) if days[j] in sw_days}
                        out["switch_day_orders"] = {days[j]: int(orders[j]) for j in range(len(days)) if days[j] in sw_days}
            out["variants"][f"{label}_N{n}"] = rec
    assert out["reproduce_desk_chain_max_abs"] < 1e-9, out["reproduce_desk_chain_max_abs"]
    # 본값은 비용 0%(docs/desk_system.md §1). 편도 0.10%는 민감도.
    out["cost_basis"] = "0bp (docs/desk_system.md §1)"
    out["robust_vs_N7"] = robust(days, closes["0bp"])
    out["robust_vs_N7_10bp"] = robust(days, closes["10bp"])

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("switches", [(s["date"], s["to"]) for s in res7["switches"]], "reproduce", out["reproduce_desk_chain_max_abs"])
    print("switch-day turnover", {d: round(t, 2) for d, t in out["switch_day_turnover"].items()}, "orders", out["switch_day_orders"])
    hdr = f"{'variant':9s} {'cost':5s} " + " ".join(f"{w:>7s}" for w in WINDOWS) + "  orders trades turnover invested"
    print(hdr)
    for name, rec in out["variants"].items():
        for tag in COSTS:
            row = " ".join(f"{100 * rec[tag][w]['ret']:7.1f}" for w in WINDOWS)
            extra = f"  {rec['orders_2026']:6d} {rec['trade_days_2026']:6d} {rec['turnover_2026']:8.1f} {rec['avg_invested']:.3f}" if tag == "0bp" else ""
            print(f"{name:9s} {tag:5s} {row}{extra}")
    for k, v in out["robust_vs_N7"].items():
        print(f"robust {k:14s} excess {100*v['excess']:+7.1f} t {v['t']:+.2f} win {100*v['win_share']:.0f}% no-top3 {100*v['excess_without_top3']:+7.1f} {v['top3_weeks']}")
    for name, rec in out["variants"].items():
        print(name, "Y26 mdd 10bp", round(100 * rec["10bp"]["Y26"]["mdd"], 1), "H2 mdd", round(100 * rec["10bp"]["H2"]["mdd"], 1))


if __name__ == "__main__":
    main()
