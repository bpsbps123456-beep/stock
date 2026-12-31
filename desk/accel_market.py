"""§20.2.5 · 가속 순위와 독립인 시장 방향 관찰. 모든 수익률은 소수, 차이만 %p."""
from __future__ import annotations

import hashlib
import json
import math
import threading
from statistics import fmean, median

from . import accel_early, config, market_analog as analog, semi_accel as sa

_LOCK = threading.Lock()


def _rate(n, total):
    return n / total if total else None


def _delta(a, b):
    return (a - b) * 100 if a is not None and b is not None else None


def _group(rows, fund, side=None):
    """ETF 적중률은 종가가 있는 날, 가속 손익은 다음 시가까지 채점된 날을 쓴다."""
    g = [r for r in rows if side is None or r[fund]["side"] == side]
    settled = [r[fund] for r in g if r[fund]["ret"] is not None]
    obs = [r for r in settled if r["ret"] != 0]
    down = sum(x["ret"] < 0 for x in obs)
    hits = sum(x["side"] * x["ret"] > 0 for x in obs)
    matched = [r["k3"] for r in g if r["k3"] is not None and r[fund]["ret"] is not None
               and r[fund]["ret"] * r[fund]["side"] > 0]
    k = [r["k3"] for r in g if r["k3"] is not None]
    excess = [r["k3"] - r["ew"] for r in g if r["k3"] is not None and r.get("ew") is not None]
    loss = sum(v < 0 for v in k)
    return dict(signals=len(g), n=len(obs), hits=hits, hit=_rate(hits, len(obs)),
                down=down, down_rate=_rate(down, len(obs)),
                flat=len(settled) - len(obs), etf_mean=fmean(x["ret"] for x in settled) if settled else None,
                hit_closed=len(matched), hit_gain=sum(x > 0 for x in matched),
                k_n=len(k), loss=loss, loss_rate=_rate(loss, len(k)),
                avg=fmean(k) if k else None, median=median(k) if k else None,
                excess=fmean(excess) if excess else None)


def summarize(rows, fund="QQQ"):
    """같은 날짜끼리만 비교한다. 신호·가격 누락은 수익 0으로 채우지 않는다."""
    from .experiments import _cum, _drawdown

    valid = [r for r in rows if r[fund]["side"] in (-1, 1)]
    base, down, up = (_group(valid, fund, side) for side in (None, -1, 1))
    closed = [r for r in valid if r["k3"] is not None]
    strategy = [r["k3"] for r in closed]
    cash = [0. if r[fund]["side"] < 0 else r["k3"] for r in closed]
    skipped = [r["k3"] for r in closed if r[fund]["side"] < 0]
    full = _cum(strategy) if closed else None
    conditional = _cum(cash) if closed else None
    return dict(base=base, down=down, up=up, abstain=len(rows) - len(valid),
                lift_pp=_delta(down["down_rate"], base["down_rate"]),
                spread_pp=_delta(down["down_rate"], up["down_rate"]),
                capture=_rate(down["down"], base["down"]),
                loss_gap_pp=_delta(down["loss_rate"], up["loss_rate"]),
                avg_gap_pp=_delta(down["avg"], up["avg"]),
                full=full, cash=conditional, gap_pp=_delta(conditional, full),
                full_mdd=_drawdown(strategy) if closed else None,
                cash_mdd=_drawdown(cash) if closed else None,
                avoided=sum(x < 0 for x in skipped), missed=sum(x > 0 for x in skipped),
                avoided_pp=-sum(x for x in skipped if x < 0) * 100,
                missed_pp=sum(x for x in skipped if x > 0) * 100)


def _history():
    path = config.ROOT / "data/derived/analysis/semi_rs_20261218/market16/history.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "e6d69b1d34abdae780edff23b6a3a6b0b4780eda5ff42e92c40acd9acc40bcdb":
        raise ValueError("가속 16세대 재현 자료 지문 불일치")
    return json.loads(raw)["rows"]


def _official(info, ledger_row, now):
    """시가→다음 시가 원장만 쓴다. 원장의 qqq·soxx는 ETF 종가 방향과 구간이 다르다."""
    t, e, x = info["decision"], info["entry"], info["exit"]
    lock = sa.N100_PICKS / f"{t}.json"
    cal = config.market_calendar()
    if not lock.exists():
        return dict(tickers=[], status="순위 잠금 대기" if now < cal.session_open(e) else "순위 잠금 없음")
    record = json.loads(lock.read_text(encoding="utf8"))
    keys = ("decision_date", "entry_date", "exit_date")
    tickers = accel_early.locked_order(record)
    stamp = sa._ts(record["locked_at"])
    if (record["rule"] != sa.N100.code or tuple(record[k] for k in keys) != (t, e, x)
            or stamp < cal.session_close(t) + sa.MEMBERS_AFTER):
        raise ValueError("공식 잠금과 결정일 불일치")
    if now < stamp:
        return dict(tickers=[], status="순위 잠금 대기")
    if now < cal.session_open(e):
        return dict(tickers=tickers, status="개장 전")
    if now < cal.session_open(x) + sa.SCORE_AFTER:
        return dict(tickers=tickers, status="다음 시가 채점 대기")
    r = ledger_row
    if not r or sa._ts(r["recorded_at"]) > now:
        return dict(tickers=tickers, status="공식 채점 지연")
    if (tuple(r[k] for k in keys) != (t, e, x) or r["tickers"] != tickers
            or [p["ticker"] for p in r["picks"]] != tickers
            or sa._ts(r["recorded_at"]) < cal.session_open(x) + sa.SCORE_AFTER):
        raise ValueError("순위와 공식 원장 불일치")
    entered = [p for p in r["picks"] if p["entry"] is not None]
    if any(not math.isfinite(p[k]) or p[k] <= 0 for p in entered for k in ("entry", "exit")):
        raise ValueError("공식 진입·청산 가격 이상")
    held = [p["exit"] / p["entry"] - 1 for p in entered]
    if (not math.isfinite(r["ret"]) or not math.isfinite(r["ew"])
            or not math.isclose(fmean(held) if held else 0., r["ret"], abs_tol=1e-7)
            or not math.isclose(r["k_ret"]["3"], r["ret"], abs_tol=1e-7)):
        raise ValueError("공식 3개 수익 불일치")
    return dict(tickers=tickers, k3=r["ret"], ew=r["ew"],
                status="대체 매도가" if r["exit_type"] == "fallback" else "채점 완료")


def _span(key, label, rows, source):
    return dict(key=key, label=label, source=source,
                start=rows[0]["entry"] if rows else None, end=rows[-1]["entry"] if rows else None,
                **{sym: summarize(rows, sym) for sym in analog.FUNDS})


def windows(history, paper):
    spans = []
    for key, label, start in [("nov", "11월 이후", "2026-11-01"), ("dec", "12월", "2026-12-01"),
                              ("q4", "4분기", "2026-10-01"), ("jul", "7월 이후", "2026-07-01")]:
        block = [r for r in history if r["entry"] >= start]
        if block:
            spans.append(_span(key, label, block, "history"))
    if history:
        spans.append(_span("last20", "마지막 20일", history[-20:], "history"))
    spans.append(_span("paper", "사전 기록", paper, "paper"))
    if len(paper) > 20:
        spans.append(_span("paper20", "사전 최근 20일", paper[-20:], "paper"))
    return spans


def _reason(error):
    if isinstance(error, (ValueError, sa.SemiAccelError)) and not isinstance(error, json.JSONDecodeError):
        return str(error)[:140]
    return f"자료 확인 필요 ({type(error).__name__})"


def _payload(now):
    stamp = sa._ts(now)
    timing = sa.timing(stamp)
    active = timing["entry"]
    cal = config.market_calendar()
    days = cal.sessions_in_range(analog.START, active).strftime("%Y-%m-%d").tolist() if active >= analog.START else []
    issues, paper, signals = [], [], {}
    try:
        official = sa.ledger_rows(sa.N100_LEDGER)
    except Exception as exc:
        official = {}
        issues.append(f"공식 원장 · {_reason(exc)}")
    # 현재 예측 잠금을 우선한다. 과거 누락일에 신호를 소급 작성하지 않는다.
    for day in reversed(days):
        info = analog.day_info(day)
        row = dict(entry=day, exit=info["exit"], decision=info["decision"], k3=None, ew=None)
        for symbol in analog.FUNDS:
            data = dict(side=None, ret=None)
            try:
                v, reason = analog.predict(symbol, info, now)
                if v:
                    data.update(side=v["side"], locked_at=v["locked_at"])
                    if day == active:
                        signals[symbol] = v
                    data["ret"] = analog.settle(v, now)
                else:
                    data["note"] = reason
            except Exception as exc:
                data["note"] = _reason(exc)
                issues.append(f"{day} {symbol} · {data['note']}")
            row[symbol] = data
        try:
            row.update(_official(info, official.get(info["decision"]), stamp))
        except Exception as exc:
            row.update(tickers=[], status="공식 비교 보류")
            issues.append(f"{day} 가속 · {_reason(exc)}")
        paper.append(row)
    paper.reverse()
    try:
        history = _history()
    except Exception as exc:
        history = []
        issues.append(f"과거 재현 · {_reason(exc)}")
    return dict(asof=sa._kst(stamp), current=analog.day_info(active), signals=signals,
                issues=issues, history=history, paper=paper, windows=windows(history, paper))


def payload(now=None):
    """방향 모듈의 오류가 다른 실험의 기록을 막지 않게 한다."""
    try:
        with _LOCK:
            return _payload(now)
    except Exception as exc:
        return dict(issue="시장 방향 확인 보류 · " + _reason(exc))


def print_report(data):
    if not data or data.get("issue"):
        print((data or {}).get("issue") or "시장 방향 기록 대기")
        return
    info = data["current"]
    last = data["paper"][-1] if data["paper"] else {}
    print(f"가속과 시장 방향 · 미국 {info['entry']} · {info['decision']} 종가까지 · 관찰용")
    for fund in analog.FUNDS:
        q = data["signals"].get(fund)
        if q:
            print(f"  {fund} " + {-1: "하락", 1: "상승", 0: "보류"}[q["side"]]
                  + f" · 상승 {q['up']} 하락 {q['down']} 보합 {q['flat']} · 사전 기록 {q['locked_at']}")
        else:
            print(f"  {fund} 보류 · " + last.get(fund, {}).get("note", "기록 대기"))

    def count(n, total):
        return f"{n}/{total}" if total else "미채점"

    for s in data["windows"]:
        if s["key"] not in ("nov", "paper"):
            continue
        print(f"  {s['start']}~{s['end']} {s['label']}")
        for fund in analog.FUNDS:
            d, u = s[fund]["down"], s[fund]["up"]
            print(f"  {fund} 하락 적중 {count(d['hits'], d['n'])} 상승 적중 {count(u['hits'], u['n'])}"
                  f" · 가속 손실 하락 예상 {count(d['loss'], d['k_n'])} 상승 예상 {count(u['loss'], u['k_n'])}")
            if s[fund]["full"] is not None:
                print(f"    공식 {s[fund]['full']:+.2%} · 하락 예상일 현금 가정 {s[fund]['cash']:+.2%} "
                      f"· 하락 적중일 중 가속 수익 {count(d['hit_gain'], d['hit_closed'])}")
    for issue in data["issues"]:
        print("  확인 ·", issue)
