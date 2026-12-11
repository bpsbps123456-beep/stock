"""한 자리 체결·순차 회계와 비용 민감도."""
from functools import lru_cache

import numpy as np
import pandas as pd

from market import (CLOSES, DAY, DAYS, EXEC_END, HOUR, MIN, OPENS, ORIG_END, P5, R1_END,
                    SIGNAL_END, base_five, kst_open, original, signal_times)


@lru_cache(None)
def old_costs():
    b = base_five("SOXS", False, False)
    monthly = original.load_monthly_costs().get("SOXS", {})
    base = original.load_costs()["SOXS"]
    month = DAYS[b["sd"]].astype("datetime64[M]").astype(str)
    return np.array([monthly.get(original.PHASES[p], {}).get(m, base[original.PHASES[p]])
                     for p, m in zip(b["ph"], month)])


def stop_or_target(b, j, last, paid, stop, target, costs, sensitivity):
    if last <= j or not (stop or target):
        return None
    sl = paid * (1 - stop)
    tp = paid * (1 + target)
    sl_hit = b["l"][j + 1:last + 1] <= sl if stop else np.zeros(last - j, bool)
    tp_cost = np.maximum(0.0002, costs[j + 1:last + 1])
    tp_hit = b["h"][j + 1:last + 1] >= tp * (1 + tp_cost) if target else np.zeros(last - j, bool)
    hit = np.flatnonzero(sl_hit | tp_hit)
    if not len(hit):
        return None
    first = int(hit[0])
    row = j + 1 + first
    if sl_hit[first]:
        return int(b["t"][row]) + P5, min(b["o"][row], sl) * (1 - costs[row]), "SL"
    # 원 연구의 지정가 매도는 호가 차감 없이 체결. 고정 양방향 비용 민감도는 매도에도 차감.
    return int(b["t"][row]) + P5, max(b["o"][row], tp) * (1 - sensitivity), "TP"


def resolve(b, j, cut, cap, stop, target, costs, pine, original_replay, sensitivity):
    t = b["t"]
    entry = int(t[j])
    paid = b["o"][j] * (1 + costs[j])
    if cap == "K2355":
        # UTC 14:55 = KST 23:55. 5분봉 시가 대용값.
        deadline = entry // DAY * DAY + 14 * HOUR + 55 * MIN
        if deadline < entry + HOUR:
            deadline += DAY
        while deadline < cut:
            row = np.searchsorted(t, deadline)
            if row < len(t) and t[row] == deadline:
                return deadline, b["o"][row] * (1 - costs[row]), "K2355"
            deadline += DAY
        return None

    sd = b["sd"][j]
    base = sd + int(entry >= CLOSES[sd] - P5)
    deadline = int(CLOSES[base + int(cap[1:])])
    jc = int(np.searchsorted(t, deadline, side="left")) - 1
    observed = deadline <= cut and jc >= j and (pine or t[jc] >= deadline - 30 * MIN)
    if original_replay and not pine and not observed:
        return None
    hit = stop_or_target(b, j, jc, paid, stop, target, costs, sensitivity)
    if hit is not None:
        return hit
    if observed:
        exact = jc + 1 < len(t) and t[jc + 1] == deadline
        price = b["o"][jc + 1] if exact else b["c"][jc]
        return deadline, price * (1 - costs[jc]), "LOC" if exact else "LOC_prev"
    return None


def simulate(candidate, config, *, extended=True, half_cost=0.0, replay=False,
             start_session=None, end_session=None, entries_after=None):
    pine = candidate == "r1"
    b = base_five("SOXS", pine, extended)
    t = b["t"]
    cut = EXEC_END if extended else R1_END if pine else ORIG_END
    cost = old_costs() if replay and not pine else np.full(len(t), half_cost)
    signals = signal_times(candidate, config["size"], config["count"], config["window"], extended)
    trades = []
    pending = None
    free_at = -1
    for signal, j in zip(signals, np.searchsorted(t, signals, side="left")):
        if j >= len(t):
            break
        if b["wall"][j] == 240:
            if j + 1 == len(t):
                continue
            j += 1
        entry = int(t[j])
        sd = b["sd"][j]
        if extended and entry >= SIGNAL_END:
            continue
        if start_session is not None and sd < start_session:
            continue
        if end_session is not None and sd >= end_session:
            break
        if entries_after is not None and signal < entries_after:
            continue
        if entry - signal > 15 * MIN or (config["kst"] and not (kst_open(signal) and kst_open(entry))):
            continue
        first_free_clock = entry if replay else signal
        if first_free_clock < free_at:
            continue
        out = resolve(b, j, cut, config["cap"], config["stop"], config["target"], cost, pine, replay, half_cost)
        paid = float(b["o"][j] * (1 + cost[j]))
        if out is None:
            if not replay:
                pending = {"signal": int(signal), "entry": entry, "entry_px": paid}
                break
            continue
        tx, price, how = out
        free_at = tx
        fill_bar = tx - P5 if how in ("SL", "TP") else tx
        trades.append({"signal": int(signal), "entry": entry, "exit": tx, "fill_bar_start": fill_bar, "session": int(sd),
                       "entry_px": paid, "exit_px": float(price), "ret": float(price / paid - 1), "how": how})
    return trades, pending


def compound(returns):
    return float(np.prod(1 + returns) - 1) if len(returns) else None


def drawdown(values):
    nav = np.r_[1., values]
    return float(np.min(nav / np.maximum.accumulate(nav) - 1))


def prices_at_regular_opens(candidate):
    b = base_five("SOXS", candidate == "r1", True)
    rows = np.searchsorted(b["t"], OPENS)
    rows = rows[rows < len(b["t"])]
    indexes = np.flatnonzero(b["t"][rows] == OPENS[:len(rows)])
    return b["t"][rows[indexes]], b["o"][rows[indexes]]


@lru_cache(None)
def daily_marks(candidate):
    return prices_at_regular_opens(candidate)


def metrics(trades, candidate=None):
    r = np.asarray([trade["ret"] for trade in trades])
    n = len(r)
    dd = drawdown(np.cumprod(1 + r)) if n else None
    cum = compound(r)
    result = {"trades": n, "cum": cum, "mdd": dd, "win": float(np.mean(r > 0)) if n else None,
              "mean": float(r.mean()) if n else None, "std": float(r.std(ddof=1)) if n >= 2 else None,
              "worst": float(r.min()) if n else None, "cum_ex_top3": compound(np.sort(r)[0:n-3]) if n > 3 else None,
              "vol_score": cum / abs(dd) if n >= 15 and dd < 0 else None}
    if candidate and n:
        t, px = daily_marks(candidate)
        nav = 1.0
        path = []
        for tr in trades:
            a, b = np.searchsorted(t, [tr["entry"], tr["exit"]], side="left")
            path.extend(nav * px[a:b] / tr["entry_px"])
            nav *= 1 + tr["ret"]
            path.append(nav)
        result["mdd_regular_open_mark"] = drawdown(path)
        result["worst_trade"] = min(trades, key=lambda tr: tr["ret"])
    return result


def timestamp(t):
    return pd.Timestamp(t, tz="UTC").tz_convert(original.ET).isoformat()
