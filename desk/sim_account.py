"""Simulated account following the desk's §3.1 / §3.3 SOXX 100-day switch strategy from 2026-11-01.

Used by the night desk UI when the user wants to see account value, P&L, target weight
comparison, equity curve, and holdings assuming they had invested strictly by the desk rules
starting on 2026-11-01 (default seed 70,000,000 KRW; linearly scalable on the client because
fees are 0 and shares are fractional).

Rules followed strictly (docs/desk_system.md §3, §3.1 & §3.3):
- Signal uses only completed sessions strictly before each trading day t (SOXX close vs 100-day SMA).
- Above/at 100-day SMA ("desk"): weekly 7-stock residual momentum model, rebalanced at session open
  on the first sim day, upon returning from defensive mode, or on ISO-week rebalance days.
- Below 100-day SMA from §3.3 cutover ("daily"): recorded daily list, only rotate on change,
  entire position exits at the daily limit after a one-cent penetration from open + 15 minutes.
- Earlier below 100-day SMA ("finviz"): frozen month-start FINVIZ defensive basket (1/7 per symbol, empty
  slots in USD cash), rebalanced at session open on the first sim day, upon entering defensive mode
  (drifted weights if mid-month), or on the month's first US trading day.
- Missing monthly basket or missing open prices: follow §3.1 ("매수와 매도를 함께 보류한다") —
  hold existing positions and cash unchanged without fabricating fills or liquidating.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from . import config, daily_allocation, daily_defense, daily_settlement, finviz_basket, strategies as S

SIM_START = "2026-11-01"
DEFAULT_SEED_KRW = 70_000_000.0  # 종목당 1,000만 원 × 7종목 (2026-12-08 사용자 결정)
_NAME_SUFFIX = re.compile(
    r"\s+(?:Common Stock|Ordinary Shares?|Class [A-Z](?: Common Stock)?|Depositary Shares|"
    r"American Depositary Shares|Inc\.?|Corporation|Corp\.?|PLC|Ltd\.?|Limited|Co\.?)\.?$",
    re.I,
)


def _short_name(raw: str) -> str:
    name = (raw or "").strip()
    for _ in range(3):
        cleaned = _NAME_SUFFIX.sub("", name).strip(" ,.-")
        if cleaned == name:
            break
        name = cleaned
    return name


def _universe_names() -> dict[str, str]:
    """Read local universe caches if available (zero network)."""
    out: dict[str, str] = {}
    for filename in ("erules_universe.json", "us_midcap_universe.json"):
        path = config.CACHE / filename
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            syms = data.get("symbols") or {}
            for tk, info in syms.items():
                if isinstance(info, dict) and info.get("name"):
                    out.setdefault(tk, _short_name(info.get("name", "")))
        except (OSError, ValueError, TypeError):
            continue
    return out


def basket_symbols_since(start: str = SIM_START, directory: Path | None = None) -> set[str]:
    """Collect tickers from all frozen defensive baskets from `start`'s month onward."""
    months_seen: set[str] = set()
    symbols: set[str] = set()
    base = directory or finviz_basket.DIRECTORY
    candidates = [base]
    real = config.real_record(base)
    if real != base:
        candidates.append(real)
    start_month = start[:7]
    for folder in candidates:
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("????-??.json")):
            month = p.stem
            if month < start_month or month in months_seen:
                continue
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                syms = rec.get("symbols")
                if isinstance(syms, list):
                    symbols.update(s for s in syms if isinstance(s, str) and s)
                    months_seen.add(month)
            except (OSError, ValueError, TypeError):
                continue
    return symbols


def _px(frame, day: str, tk: str) -> float | None:
    if tk not in frame.columns or day not in frame.index:
        return None
    val = float(frame.at[day, tk])
    return val if math.isfinite(val) and val > 0 else None


def _soxx_state(book, k: int) -> bool | None:
    """SOXX close >= 100-session SMA using the 100 completed sessions ending at k - 1."""
    if k < 100 or "SOXX" not in book.cls.columns:
        return None
    window = book.cls["SOXX"].iloc[k - 100 : k].to_numpy(float)
    if len(window) < 100 or not (np.isfinite(window) & (window > 0)).all():
        return None
    return bool(window[-1] >= window.mean())


def _drifted_basket_weights(book, basket: dict, signal_day: str) -> dict[str, float] | None:
    symbols = basket["symbols"]
    if not symbols:
        return {}
    first = basket["effective_date"]
    if first not in book.opn.index or signal_day not in book.cls.index:
        return None
    ratios = []
    for tk in symbols:
        o = _px(book.opn, first, tk)
        c = _px(book.cls, signal_day, tk)
        if o is None or c is None:
            return None
        ratios.append(c / o)
    total = (7 - len(symbols)) + sum(ratios)
    if total <= 0:
        return None
    return {tk: r / total for tk, r in zip(symbols, ratios)}


def _name_lookup(book, extra_names: dict[str, str] | None = None) -> dict[str, str]:
    out = _universe_names()
    if extra_names:
        out.update(extra_names)
    for key, tk in getattr(book, "ticker", {}).items():
        nm = getattr(book, "names", {}).get(key)
        if nm:
            out[tk] = _short_name(nm)
    return out


def simulate(
    book,
    path,
    quotes: dict | None = None,
    *,
    start: str = SIM_START,
    seed_krw: float = DEFAULT_SEED_KRW,
    load_basket=None,
    load_daily=None,
    settle_daily=None,
    _paper_multiple: float | None = None,
    names: dict[str, str] | None = None,
) -> dict | None:
    """Replay the §3.1 / §3.3 switch strategy from `start` with `seed_krw`, marked live with `quotes`."""
    days = getattr(book, "days", [])
    if not days or "SOXX" not in getattr(book, "cls", {}):
        return None
    k0 = next((i for i, d in enumerate(days) if d >= start), None)
    if k0 is None or k0 < 1:
        return None

    fx = np.asarray(book.fx, float)
    fx_start = float(fx[k0 - 1]) if math.isfinite(fx[k0 - 1]) and fx[k0 - 1] > 0 else float(fx[k0])
    if not (math.isfinite(fx_start) and fx_start > 0):
        return None
    seed_usd = float(seed_krw) / fx_start

    daily_loader = load_daily or daily_allocation.load
    settle = settle_daily or daily_settlement.settlement
    pending_since = None
    basket_loader = load_basket or finviz_basket.load_basket
    basket_cache: dict[str, dict | None] = {}

    def get_basket(day: str) -> dict | None:
        m = day[:7]
        if m not in basket_cache:
            try:
                basket_cache[m] = basket_loader(day)
            except Exception:
                basket_cache[m] = None
        b = basket_cache[m]
        if b and day < b["effective_date"]:
            return None
        return b

    path_days = getattr(path, "days", [])
    path_weights = getattr(path, "weights", None)
    path_idx = {d: i for i, d in enumerate(path_days)} if path_weights is not None else {}
    rebalances = getattr(path, "rebalances", {})
    quotes = quotes or {}
    name_map = _name_lookup(book, names) if _paper_multiple is None else {}

    shares: dict[str, float] = {}
    avg_cost: dict[str, float] = {}
    opened: dict[str, str] = {}
    last_known: dict[str, float] = {}
    cash = seed_usd
    realized = 0.0
    mode: str | None = None
    basket_month: str | None = None
    paused = False
    pause_reason: str | None = None
    ref_weights: dict[str, float] = {}
    events: list[dict] = []

    def rebalance_at_open(target: dict[str, float], day: str, prev_day: str, new_mode: str, reason: str) -> bool:
        nonlocal cash, realized, mode
        all_tks = set(shares) | set(target)
        open_px: dict[str, float] = {}
        for tk in all_tks:
            px = _px(book.opn, day, tk)
            if px is None:
                if tk in target or new_mode == "daily" or mode == "daily":
                    return False  # never invent a fill for a target buy/rebalance
                px = _px(book.cls, prev_day, tk) or last_known.get(tk) or avg_cost.get(tk)
            if px is None or px <= 0:
                return False
            open_px[tk] = px

        eq_open = cash + sum(q * open_px[tk] for tk, q in shares.items())
        if eq_open <= 0:
            return False

        # Sells / trims first
        for tk in list(shares):
            cur_q = shares[tk]
            want_q = (target.get(tk, 0.0) * eq_open) / open_px[tk] if tk in target else 0.0
            if cur_q > want_q + 1e-12:
                sell_q = cur_q - want_q
                realized += sell_q * (open_px[tk] - avg_cost[tk])
                cash += sell_q * open_px[tk]
                if want_q <= 1e-12:
                    del shares[tk]
                    del avg_cost[tk]
                    opened.pop(tk, None)
                else:
                    shares[tk] = want_q

        # Buys / adds
        for tk, wt in target.items():
            if wt <= 0:
                continue
            cur_q = shares.get(tk, 0.0)
            want_q = (wt * eq_open) / open_px[tk]
            if want_q > cur_q + 1e-12:
                buy_q = want_q - cur_q
                old_cost = cur_q * avg_cost.get(tk, 0.0)
                new_cost = old_cost + buy_q * open_px[tk]
                shares[tk] = want_q
                avg_cost[tk] = new_cost / want_q
                if tk not in opened:
                    opened[tk] = day
                cash -= buy_q * open_px[tk]
            last_known[tk] = open_px[tk]

        if abs(cash) < 1e-7:
            cash = 0.0
        mode = new_mode
        events.append({"date": day, "mode": new_mode, "reason": reason, "count": len(target)})
        return True

    def daily_session(day, prev_day):
        nonlocal realized, cash, basket_month, ref_weights
        record = daily_loader(day)
        if not record or record["late"]:
            return f"{day} 개장 전 방어 기록이 없어 당시 보유를 유지합니다."
        if record["signal_date"] != prev_day:
            raise daily_defense.Unavailable(f"{day} 전 거래일이 일치하지 않아 정산을 보류합니다.")
        info = {r["ticker"]: r for r in record["names"]}
        if not record["changed"] and (mode != "daily" or not set(shares) <= info.keys()):
            return f"{day} 명단 교체 기록이 없어 다음 교체까지 보유를 유지합니다."
        if not shares and not record["changed"]:
            return None  # all lots sold earlier
        bars = settle(record)
        # Check raw intraday levels against the split-adjusted book before mutating any lot.
        for tk in (info if record["changed"] else shares):
            close = _px(book.cls, day, tk)
            if not close or abs(bars[tk]["last"] / close - 1) > 0.03:
                raise daily_defense.Unavailable(f"{day} {tk} 종가·주식분할 확인 대기")
        if record["changed"]:
            weights = {tk: r["weight"] for tk, r in info.items()}
            if "allocation" in record:
                reason = "5종목 추적 · 상위 4종목 각 25%"
            else:
                reason = "매일 결합 5종목 시작" if mode != "daily" else "결합 순위 변동 · 명단 교체"
            if not rebalance_at_open(weights, day, prev_day, "daily", reason):
                raise daily_defense.Unavailable(f"{day} 방어 종목 교체 시가 확인 대기")
            ref_weights = weights
            basket_month = None
        if _paper_multiple == 0:
            return None  # paper control, regular rotations only
        for tk in list(shares):
            limit = daily_defense.limit_price(avg_cost[tk], info[tk]["volatility"], multiple=_paper_multiple)
            if not daily_settlement.reached(bars[tk]["high"], limit):
                continue
            qty, basis = shares.pop(tk), avg_cost.pop(tk)
            opened.pop(tk, None)
            cash += qty * limit
            realized += qty * (limit - basis)
            ref_weights.pop(tk, None)
            events.append(dict(date=day, mode="daily", kind="profit", reason=f"{tk} 전량 익절",
                               ticker=tk, basis=basis, price=limit, rate=info[tk]["rate"], count=len(shares)))
        return None

    hist_dates: list[str] = [start]
    hist_usd: list[float] = [seed_usd]
    hist_krw: list[float] = [float(seed_krw)]
    sim_days: list[str] = []

    for k in range(k0, len(days)):
        day = days[k]
        prev_day = days[k - 1]
        soxx_on = _soxx_state(book, k)
        if day >= daily_defense.RULE.effective and soxx_on is None:
            pending_since, paused, pause_reason = day, True, f"{day} SOXX 100일선 확인 대기"
            break

        if soxx_on is True:
            p_i = path_idx.get(day)
            need_rebal = (k == k0) or (mode != "desk") or (day in rebalances)
            if p_i is not None and need_rebal:
                raw_w = path.weights[p_i]
                target = {book.ticker[key]: wt for key, wt in raw_w.items() if wt > 0}
                reason = "11/1 시작 · 주간 7종목" if k == k0 else ("100일선 회복 · 주간 7종목" if mode != "desk" else "주간 정기 교체")
                if rebalance_at_open(target, day, prev_day, "desk", reason):
                    ref_weights = dict(target)
                    basket_month = None
                    paused = False
                    pause_reason = None
                elif mode == "daily":
                    pending_since, paused, pause_reason = day, True, f"{day} 주간 전환 시가 확인 대기"
                    break
            elif p_i is not None:
                paused = False
                pause_reason = None
        elif soxx_on is False and day >= daily_defense.RULE.effective:
            try:
                pause_reason = daily_session(day, prev_day)
                paused = bool(pause_reason)
            except daily_defense.Unavailable as exc:
                pending_since, paused, pause_reason = day, True, str(exc)
                break  # never seal an unpriced fill or any dependent NAV
        elif soxx_on is False:
            basket = get_basket(day)
            if basket is not None:
                need_rebal = (k == k0) or (mode != "finviz") or (day == basket["effective_date"]) or (basket_month != day[:7])
                if need_rebal:
                    if day == basket["effective_date"]:
                        target = {tk: 1.0 / 7.0 for tk in basket["symbols"]}
                    else:
                        target = _drifted_basket_weights(book, basket, prev_day)
                    if target is not None:
                        reason = (
                            "11/1 시작 · 방어 종목"
                            if k == k0
                            else ("100일선 이탈 · 방어 전환" if mode != "finviz" else "월초 방어 종목 교체")
                        )
                        if rebalance_at_open(target, day, prev_day, "finviz", reason):
                            ref_weights = dict(target)
                            basket_month = day[:7]
                            paused = False
                            pause_reason = None
                    else:
                        paused = True
                        pause_reason = f"{int(day[5:7])}월 방어 종목 가격 확인 대기로 기존 보유를 유지하고 있어요"
                else:
                    paused = False
                    pause_reason = None
            else:
                paused = True
                if shares:
                    prev_m = f"{int(basket_month[5:7])}월 " if basket_month else ""
                    pause_reason = f"{int(day[5:7])}월 방어 종목 명단이 미수집되어 {prev_m}보유 종목을 그대로 유지 중이에요"
                else:
                    pause_reason = f"{int(day[5:7])}월 방어 종목 명단이 없어 현금으로 대기 중이에요"

        sim_days.append(day)
        # Mark end-of-day value at session close
        day_val = cash
        for tk, q in shares.items():
            cpx = _px(book.cls, day, tk)
            if cpx is not None:
                last_known[tk] = cpx
            else:
                cpx = last_known.get(tk) or avg_cost.get(tk, 0.0)
            day_val += q * cpx
        day_fx = float(fx[k]) if math.isfinite(fx[k]) and fx[k] > 0 else fx_start
        hist_dates.append(day)
        hist_usd.append(day_val)
        hist_krw.append(day_val * day_fx)

    # TIME ETF aligned to the exact same start (KRX close pricing prev_day before first US open)
    etf_krw: list[float | None] = [float(seed_krw)]
    etf_ret: float | None = None
    etf_through: str | None = None
    if getattr(book, "etf", None) is not None and len(book.etf):
        aligned = S.etf_index(book, [days[k0 - 1], *sim_days])
        for v in aligned[1:]:
            etf_krw.append(float(seed_krw * v / 100.0) if math.isfinite(v) else None)
        ok = np.flatnonzero(np.isfinite(aligned[1:]))
        if len(ok):
            last_i = int(ok[-1])
            etf_ret = float(aligned[1 + last_i] / 100.0 - 1.0)
            etf_through = sim_days[last_i]
    else:
        etf_krw.extend([None] * len(sim_days))

    # Live mark-to-market using current quotes (falling back to latest close)
    if pending_since:
        quotes = {}
    last_fx = fx[k0 - 1 + len(sim_days)]
    fx_now = float(last_fx) if math.isfinite(last_fx) and last_fx > 0 else fx_start
    positions = []
    market_value = 0.0
    for tk, q in shares.items():
        if q <= 1e-9:
            continue
        qv = quotes.get(tk) or {}
        live_px = qv.get("price")
        if live_px is None or not (math.isfinite(live_px) and live_px > 0):
            live_px = last_known.get(tk) or avg_cost.get(tk)
        val = q * live_px if live_px else 0.0
        cost = q * avg_cost[tk]
        pnl = val - cost
        market_value += val
        positions.append({
            "ticker": tk,
            "name": name_map.get(tk, ""),
            "qty": q,
            "avg_cost": avg_cost[tk],
            "price": live_px,
            "value": val,
            "value_krw": val * fx_now,
            "cost": cost,
            "pnl": pnl,
            "pnl_pct": pnl / cost if cost > 0 else 0.0,
            "opened": opened.get(tk, days[k0]),
        })

    equity_usd = market_value + max(cash, 0.0)
    equity_krw = equity_usd * fx_now
    for p in positions:
        p["weight"] = p["value"] / equity_usd if equity_usd > 0 else 0.0
    positions.sort(key=lambda r: -r["value"])

    unrealized = sum(p["pnl"] for p in positions)
    pnl_usd = equity_usd - seed_usd
    pnl_krw = equity_krw - float(seed_krw)
    pnl_usd_pct = equity_usd / seed_usd - 1.0 if seed_usd > 0 else 0.0
    pnl_krw_pct = equity_krw / float(seed_krw) - 1.0 if seed_krw > 0 else 0.0

    curve = np.asarray(hist_krw, float)
    peak = np.maximum.accumulate(curve)
    dd = curve / peak - 1.0
    mdd_krw = float(dd.min()) if len(dd) else 0.0
    dd_now_krw = float(dd[-1]) if len(dd) else 0.0

    ref_targets = [{"ticker": tk, "weight": w} for tk, w in sorted(ref_weights.items(), key=lambda x: -x[1])]
    ref_cash_target = max(0.0, 1.0 - sum(ref_weights.values()))

    return {
        "start_date": start,
        "first_trade_date": days[k0],
        "as_of": hist_dates[-1],
        "pending_since": pending_since,
        "seed_krw": float(seed_krw),
        "seed_usd": seed_usd,
        "fx_start": fx_start,
        "fx_now": fx_now,
        "equity": equity_usd,
        "equity_krw": equity_krw,
        "market_value": market_value,
        "cash": cash,
        "realized": realized,
        "unrealized": unrealized,
        "pnl_usd": pnl_usd,
        "pnl_usd_pct": pnl_usd_pct,
        "pnl_krw": pnl_krw,
        "pnl_krw_pct": pnl_krw_pct,
        "etf_return_krw": etf_ret,
        "etf_through": etf_through,
        "vs_etf_krw": (pnl_krw_pct - etf_ret) if etf_ret is not None else None,
        "mdd_krw": mdd_krw,
        "dd_now_krw": dd_now_krw,
        "mode": mode,
        "basket_month": basket_month,
        "paused": paused,
        "pause_reason": pause_reason,
        "reference_targets": ref_targets,
        "reference_cash_target": ref_cash_target,
        "positions": positions,
        "events": events,
        "history": {
            "dates": hist_dates,
            "usd": hist_usd,
            "krw": hist_krw,
            "etf_krw": etf_krw,
        },
    }


def dashboard(book, path, quotes=None, *, load_daily=None, settle_daily=None, **options):
    """Compare four fixed paper exits from the cutover on the same opening portfolio.

    Only the normal simulation leaves this function with positions and actions. The
    three counterfactuals supply aggregate close-to-close numbers, never orders.
    """
    inputs = {}
    bars = {}

    def signal(day):
        if day not in inputs:
            inputs[day] = (load_daily or daily_allocation.load)(day)
        return inputs[day]

    def settlement(record):
        day = record["session"]
        if day not in bars:
            bars[day] = (settle_daily or daily_settlement.settlement)(record)
        return bars[day]

    params = dict(options, load_daily=signal, settle_daily=settlement)
    sim = simulate(book, path, quotes, **params)
    if sim is None:
        return None
    start = daily_defense.RULE.effective
    days = sim["history"]["dates"]
    # Index 0 is the original seed. Include the last pre-cutover close in each drawdown.
    first = next((i for i in range(1, len(days)) if days[i] >= start), len(days))
    comp = sim["exit_comparison"] = dict(start=start, through=days[-1], sessions=len(days) - first,
                                         defense=len(inputs), rows=[], pending=sim["pending_since"])
    if first == len(days) or comp["pending"]:
        return sim
    comp["skipped"] = sum(not rec or rec["late"] for rec in inputs.values())
    current = daily_defense.RULE.multiplier
    rows = []
    for multiple in (0.8, current, 1.2, 0.0):
        alt = sim if multiple == current else simulate(book, path, _paper_multiple=multiple, **params)
        if not alt or alt["pending_since"] or alt["history"]["dates"] != days:
            comp["pending"] = (alt or {}).get("pending_since") or days[-1]
            return sim  # do not compare unequal windows or report partial summaries
        nav = np.asarray(alt["history"]["krw"][first - 1:], dtype=float)
        if not (np.isfinite(nav) & (nav > 0)).all():
            comp["pending"] = days[-1]
            return sim
        rows.append(dict(
            multiple=multiple, active=multiple == current,
            gain=float(nav[-1] / nav[0] - 1),
            drawdown=float(np.min(nav / np.maximum.accumulate(nav)) - 1),
            exits=sum(e.get("kind") == "profit" and e["date"] >= start for e in alt["events"]),
        ))
    comp["rows"] = rows
    return sim
