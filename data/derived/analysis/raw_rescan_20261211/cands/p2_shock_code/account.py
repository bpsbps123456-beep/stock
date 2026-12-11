
"""One position, zero trading costs, and window-local forward validation."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

from download import CANDS, ET, ROOT, START, END
from gbrc import manifest

NS_MIN = 60_000_000_000
DAY_END = "2026-12-11"
Q4 = "2026-10-01"
TIE = 1e-12


@dataclass(frozen=True, slots=True)
class Order:
    symbol: str
    signal: int
    entry: int
    release: int
    cost: float
    proceeds: float
    reason: str = ""

    @property
    def ret(self):
        return self.proceeds / self.cost - 1


def stamp(day):
    return pd.Timestamp(day, tz=ET).as_unit("ns").value


def fmt_stamp(ns):
    return pd.Timestamp(ns, tz="UTC", unit="ns").tz_convert(ET).isoformat()


def is_awake(times):
    idx = pd.DatetimeIndex(times, tz="UTC").tz_convert("Asia/Seoul")
    return np.asarray(idx.hour >= 8)


def one_slot(orders, first=START, stop=DAY_END):
    """Each list has chronological order with alphabetic symbol tie-break."""
    start, end = stamp(first), stamp(stop)
    release = start - 1
    trades, pending_cancellations, unfinished = [], 0, 0
    for o in orders:
        if o.signal >= end:
            break
        if o.signal < start or o.signal <= release:
            continue
        release = o.release
        if o.entry < 0:
            pending_cancellations += 1
        elif o.release >= end:
            unfinished += 1
        else:
            assert o.signal <= o.entry < o.release
            assert o.cost > 0 and o.proceeds > 0
            trades.append(o)
    return trades, pending_cancellations, unfinished


def compound(returns):
    return float(np.prod(1 + np.asarray(returns, dtype=float)) - 1)


def drawdown(nav):
    return float(np.min(nav / np.maximum.accumulate(nav) - 1))


def metrics(trades, marks=None, cancellations=None, unfinished=None):
    r = np.array([t.ret for t in trades])
    n = len(r)
    wealth = np.r_[1, np.cumprod(1 + r)]
    worst = min(trades, key=lambda t: t.ret, default=None)
    order = np.argsort(-r)
    without_top = r[np.setdiff1d(np.arange(n), order[:3])]
    marked_mdd = None
    if marks is not None:
        mtm = [1.0]
        for i, t in enumerate(trades):
            ts, px = marks[t.symbol]
            j = np.searchsorted(ts, t.entry, side="right")
            k = np.searchsorted(ts, t.release, side="left")
            mtm.extend(wealth[i] * px[j:k] / t.cost)
            mtm.append(wealth[i + 1])
        marked_mdd = drawdown(np.asarray(mtm))
    return {
        "trades": n, "cum": float(wealth[-1] - 1), "mdd": drawdown(wealth),
        "mdd_marked_rth_close_and_exits": marked_mdd,
        "win": float((r > 0).mean()) if n else None,
        "mean": float(r.mean()) if n else None,
        "std": float(r.std(ddof=1)) if n > 1 else None,
        "worst_trade": (dict(symbol=worst.symbol, entry=fmt_stamp(worst.entry), exit=fmt_stamp(worst.release),
                             return_=worst.ret, exit_type=worst.reason) if worst else None),
        "cum_without_top_3": compound(without_top) if n > 3 else None,
        "cost_sensitivity": {str(c): compound((1 + r) * (1 - c) / (1 + c) - 1)
                             for c in (0.001, 0.0025)},
        "cancelled_orders": cancellations, "unfinished_positions": unfinished,
    }


def eval_window(orders, first=START, stop=DAY_END, marks=None):
    trades, cancellations, unfinished = one_slot(orders, first, stop)
    return metrics(trades, marks, cancellations, unfinished)


def slice_trades(trades, first, stop):
    lo, hi = stamp(first), stamp(stop)
    return [t for t in trades if lo <= t.release < hi]


def pick(scores, by, eligible=lambda k, v: True):
    values = {k: by(v) for k, v in scores.items() if eligible(k, v)}
    if not values:
        return []
    best = max(values.values())
    return [k for k, score in values.items() if abs(score - best) <= TIE]


def winners(ties, scores, configs, score=None):
    if not ties:
        return None
    res = [dict(config=configs[k], metrics=scores[k]) for k in ties]
    return {
        "count": len(res), "settings": res, "cum_mean": float(np.mean([scores[k]["cum"] for k in ties])),
        "cum_worst": min(scores[k]["cum"] for k in ties),
        "mdd_worst": min(scores[k]["mdd"] for k in ties),
        "score": score(scores[ties[0]]) if score else None,
    }


def volatility(m):
    return m["cum"] / abs(m["mdd"])


def estimate_forward(orders, configs, first, stop, after, end):
    train = {k: eval_window(rows, first, stop) for k, rows in orders.items()}
    ties = pick(train, lambda m: m["cum"], lambda k, m: m["trades"] > 0)
    test = {k: eval_window(orders[k], after, end) for k in ties}
    risk = pick(train, volatility, lambda k, m: m["trades"] >= 15 and m["mdd"] < 0)
    risk_test = {k: eval_window(orders[k], after, end) for k in risk}
    return dict(train=[first, stop], test=[after, end],
                train_raw_winners=winners(ties, train, configs), test_raw_winners=winners(ties, test, configs),
                train_vol_winners=winners(risk, train, configs, volatility),
                test_vol_winners=winners(risk, risk_test, configs))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_inputs(folder, paths, provider):
    dst = folder / "inputs_manifest.json"
    if dst.exists():
        m = manifest.verify(dst)
        actual = {(ROOT / e["path"]).resolve() for e in m["files"]}
        if actual != {Path(p).resolve() for p in paths}:
            raise manifest.ManifestMismatch("The input file list changed")
    else:
        m = manifest.write(dst, paths, provider=provider)
    return dict(manifest=dst.relative_to(ROOT).as_posix(), sha12=manifest.sha12(m), files=len(m["files"]))


def summarize(id_, source, rule, baseline, configs, rows, marks, paths, notes, implementable,
              confirmation, provider, auxiliary=None, half_year=None):
    folder = CANDS / id_
    used = save_inputs(folder, paths, provider)
    scores = {k: eval_window(orders) for k, orders in rows.items()}
    for k in {baseline, *pick(scores, lambda m: m["cum"]),
              *pick(scores, volatility, lambda k, m: m["trades"] >= 15 and m["mdd"] < 0)}:
        scores[k] = eval_window(rows[k], marks=marks)
    trades, _, _ = one_slot(rows[baseline])
    months = pd.date_range(START, DAY_END, freq="MS").strftime("%Y-%m-%d").tolist() + [DAY_END]
    monthly = {first[:7]: eval_window_marks(trades, first, stop, marks)
               for first, stop in zip(months, months[1:])}
    periods = {"jul_sep": eval_window_marks(trades, START, Q4, marks),
               "oct_dec": eval_window_marks(trades, Q4, DAY_END, marks)}
    fwd = estimate_forward(rows, configs, START, "2026-09-30", Q4, DAY_END)
    fwd["rolling_two_month"] = [
        estimate_forward(rows, configs, months[i-2], months[i], months[i], months[i+1])
        for i in range(2, len(months)-1)
    ]
    base = scores[baseline]
    f = fwd["test_raw_winners"]
    promising = base["trades"] >= 15 and all(m > 0 for m in (
        base["cum"], periods["jul_sep"]["cum"], periods["oct_dec"]["cum"], f["cum_mean"] if f else 0
    ))
    result = dict(id=id_, source_folder=source, rule=rule, window=dict(start=START, data_end=END, timezone=ET),
                  baseline_config=configs[baseline], baseline_rule_metrics=base,
                  max_point=winners(pick(scores, lambda m: m["cum"]), scores, configs),
                  vol_adjusted_best=winners(pick(scores, volatility,
                      lambda k, m: m["trades"] >= 15 and m["mdd"] < 0), scores, configs, volatility),
                  zero_drawdown_settings=[dict(config=configs[k], trades=m["trades"], cum=m["cum"],
                                               eligible_minimum=m["trades"] >= 15)
                                          for k, m in scores.items() if m["mdd"] == 0 and m["trades"]],
                  forward=fwd, monthly=monthly, period_metrics=periods, half_year_reference=half_year,
                  configs_tested=len(configs), overfit_line=None, data_inputs=used,
                  implementable_kst=implementable, tradingview_ready=True, notes=notes,
                  confirmation=confirmation, promising=promising,
                  grid_results=[dict(config=configs[k], metrics=m) for k, m in scores.items()],
                  auxiliary=auxiliary)
    write_json(folder / "results" / "result.json", result)
    return result, trades


def eval_window_marks(trades, first, stop, marks):
    return metrics(slice_trades(trades, first, stop), marks)


def pack_summary(results):
    out = []
    for r in results:
        m = r["baseline_rule_metrics"]
        f = r["forward"]["test_raw_winners"]
        kst = r["implementable_kst"]["restricted_metrics"]
        out.append(dict(id=r["id"], trades=m["trades"], cum=m["cum"], mdd=m["mdd"],
                        jul_sep=r["period_metrics"]["jul_sep"]["cum"],
                        oct_dec=r["period_metrics"]["oct_dec"]["cum"],
                        forward_oct_dec=f["cum_mean"] if f else None, promising=r["promising"],
                        kst_cum=kst["cum"] if kst else None,
                        max_cum=r["max_point"]["cum_mean"], vol_score=(r["vol_adjusted_best"] or {}).get("score")))
    write_json(CANDS / "p2_shock_summary.json", dict(candidates=out))
