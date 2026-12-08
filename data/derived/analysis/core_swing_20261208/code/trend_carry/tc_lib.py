"""갈래 A2 trend_carry 공용 함수: 추세 등급 재현, 7종목 주간 규칙 재현 엔진, 변형 정책 (2026-12-08, Path-Q 연구).

- 추세 등급: 각 주간 리밸런스(첫 미국 거래일 k)의 결정 종가 = book.days[k-1]에 추세 탭이 보였을 등급을
  desk/trend.py indicators·score_table·grade_table로 다시 계산한다. 모집단은 common.both_members(리밸런스일)의
  미국 종목, 순위도 미국 종목끼리. 대체 이력(SKHY→000660.KS) 처리는 tab_compare compare.trend_letters를 그대로 옮겼다
  (그 파일은 지운 desk.giant를 import하므로 부르지 않는다).
- 규칙 엔진: desk.strategies.run_model과 같은 루프(밤사이 시가 흐름 → 주 첫 거래일 시가에 목표 비중 → 종가 평가)를
  정책 함수로 목표만 바꿔 다시 돌린다. 변형 없는 정책은 run_model(book).close와 1e-9 안에서 같아야 한다.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402

import watchlist  # noqa: E402
from desk import config, strategies as S, trend  # noqa: E402

TAB_BARS = os.path.join(C.ROOT, "data/derived/analysis/tab_compare_20261208/cache/bars")
CACHE = os.path.join(C.CACHE, "trend_carry")
OUT = os.path.join(C.RESULTS, "trend_carry")
END = C.END


# ───────────────────────── 자료 ─────────────────────────
def tab_bars(symbols) -> dict[str, pd.DataFrame]:
    """tab_compare 일봉 캐시(yfinance, 분할 반영·배당 미반영, 12/7까지)."""
    out = {}
    for s in sorted(set(symbols)):
        p = os.path.join(TAB_BARS, f"{s.replace('/', '_').replace('^', '_')}.parquet")
        if os.path.exists(p):
            b = pd.read_parquet(p)[["Open", "High", "Low", "Close", "Volume"]].astype(float)
            b.index = pd.DatetimeIndex(b.index).tz_localize(None).normalize()
            b = b[b.index <= pd.Timestamp(END)]
            if len(b):
                out[s] = b
    return out


def proxy_of(sym: str) -> str | None:
    alias = watchlist.AI_UNIVERSE_ALIASES.get(sym)
    return alias if alias and "." in alias else None


# ───────────────────────── 추세 등급 재현 ─────────────────────────
def trend_state(day: pd.Timestamp, syms, ind_all: dict, cal_all: pd.DatetimeIndex) -> pd.DataFrame:
    """그 결정 종가에 추세 탭이 보였을 일별 등급(= 다음 주 주간 등급)·점수 백분위·상승 배열.

    compare.trend_letters의 논리를 그대로 옮기고 pct·up·down도 함께 돌려준다."""
    ind, ref, proxied = {}, set(), set()
    for sym in syms:
        own = ind_all.get(sym)
        own = own.loc[:day] if own is not None else None
        use, proxy_used = own, False
        alt = ind_all.get(proxy_of(sym) or "")
        if alt is not None:
            alt = alt.loc[:day]
            if (own is None or len(own) < trend.MIN_BARS) and len(alt) >= trend.MIN_BARS:
                use, proxy_used = alt, True
        if use is not None and len(use):
            ind[sym] = use
            if proxy_used:
                proxied.add(sym)
            else:
                ref.add(sym)
    cal = cal_all[cal_all <= day][-(trend.SMOOTH + 5):]
    pct, _, _ = trend.score_table(ind, cal, ref)
    letters = trend.grade_table(pct.iloc[-1:], ind, cal[-1:]).iloc[-1]
    up = trend._wide(ind, "up", cal[-1:]).iloc[-1]
    down = trend._wide(ind, "down", cal[-1:]).iloc[-1]
    rows = []
    for sym in syms:
        g = letters.get(sym) if sym in letters.index else None
        p = pct[sym].iloc[-1] if sym in pct.columns else np.nan
        rows.append({"symbol": sym, "grade": g if isinstance(g, str) else None,
                     "trend_pct": float(p) if p is not None and np.isfinite(p) else np.nan,
                     "up": (None if sym not in up.index or pd.isna(up[sym]) else bool(up[sym])),
                     "down": (None if sym not in down.index or pd.isna(down[sym]) else bool(down[sym])),
                     "proxy_used": sym in proxied, "has_bars": sym in ind})
    return pd.DataFrame(rows)


def rebalance_days(book: S.Book, start: str = config.MODEL_START) -> list[int]:
    """run_model이 주간 결정을 시도하는 세션 인덱스(주 첫 거래일, 그리고 첫 세션)."""
    days = [d for d in book.days if d >= start]
    k0 = book.days.index(days[0])
    out = []
    for k in range(k0, len(book.days)):
        if k == k0 or S.iso_week(book.days[k]) != S.iso_week(book.days[k - 1]):
            out.append(k)
    return out


def build_signals(book: S.Book, bars: dict, *, verbose: bool = False) -> dict:
    """리밸런스 시도일마다: 규칙 순위(상태 무관), 추세 상태표(결정 종가 기준), D 비율."""
    ind_all = {s: trend.indicators(b) for s, b in bars.items()}
    cal_all = bars["QQQ"].index
    sig = {}
    for k in rebalance_days(book):
        day = book.days[k]
        pdf, ranked = S.momentum_ranking(book, k, day)
        if not ranked:
            sig[k] = {"day": day, "ranked": [], "trend": None}
            continue
        dclose = pd.Timestamp(book.days[k - 1])
        mem = C.both_members(day)
        ts = trend_state(dclose, mem, ind_all, cal_all)
        graded = ts["grade"].dropna()
        sig[k] = {"day": day, "decision": book.days[k - 1], "pdf": pdf, "ranked": ranked, "trend": ts,
                  "n_pop": len(mem), "n_graded": int(len(graded)),
                  "d_share": float((graded == "D").mean()) if len(graded) else np.nan}
        if verbose:
            print(day, "pop", len(mem), "graded", len(graded), "S", int((graded == "S").sum()),
                  "D share", round(sig[k]["d_share"], 3), flush=True)
    return sig


# ───────────────────────── 엔진 ─────────────────────────
class Prices:
    """key → (시가, 종가) 배열(book.days 기준)."""

    def __init__(self, opn: dict, cls: dict):
        self.o, self.c = opn, cls

    @classmethod
    def from_book(cls, book: S.Book):
        o, c = {}, {}
        for key in book.keys:
            tk = book.ticker[key]
            if tk in book.opn.columns:
                o[key] = book.opn[tk].to_numpy(float)
                c[key] = book.cls[tk].to_numpy(float)
        return cls(o, c)

    @classmethod
    def from_bars(cls, bars: dict, days: list[str]):
        idx = pd.DatetimeIndex(days)
        o, c = {}, {}
        for s, b in bars.items():
            o[s] = b["Open"].reindex(idx).to_numpy(float)
            c[s] = b["Close"].reindex(idx).to_numpy(float)
        return cls(o, c)


def run_path(book: S.Book, prices: Prices, policy, start: str = config.MODEL_START) -> dict:
    """run_model과 같은 루프. policy(k, day, selected) → None(그 주 결정 없음) 또는 (target, selected, info).

    반환: days, value(시가), close(종가), turnover(리밸런스 시가의 매매 비중 합, 세션별), targets, infos."""
    days = [d for d in book.days if d >= start]
    k0 = book.days.index(days[0])
    n = len(days)
    value = np.empty(n)
    close = np.empty(n)
    turn = np.zeros(n)
    w: dict = {}
    selected: set = set()
    have_last = False
    targets, infos = {}, {}
    v = 1.0
    for i, k in enumerate(range(k0, len(book.days))):
        day = book.days[k]
        if i > 0 and w:
            rets = {}
            for key in w:
                o = prices.o.get(key)
                if o is None or not (np.isfinite(o[k]) and np.isfinite(o[k - 1]) and o[k - 1] > 0):
                    rets[key] = 0.0
                else:
                    rets[key] = o[k] / o[k - 1] - 1
            gross = sum(wt * rets[key] for key, wt in w.items())
            cash = 1.0 - sum(w.values())
            total = sum(wt * (1 + rets[key]) for key, wt in w.items()) + cash
            w = {key: wt * (1 + rets[key]) / total for key, wt in w.items()}
            v = v * (1 + gross)
        value[i] = v
        if not have_last or S.iso_week(day) != S.iso_week(book.days[k - 1]):
            res = policy(k, day, selected)
            if res is not None:
                target, selected, info = res
                keys = set(w) | set(target)
                turn[i] = sum(abs(target.get(x, 0.0) - w.get(x, 0.0)) for x in keys)
                w = dict(target)
                targets[day] = dict(target)
                infos[day] = info
                have_last = True
        if w:
            g = 0.0
            for key, wt in w.items():
                o, c = prices.o.get(key), prices.c.get(key)
                if o is None:
                    continue
                ok, ck = o[k], c[k]
                if np.isfinite(ok) and np.isfinite(ck) and ok and ck:
                    g += wt * (ck / ok - 1)
            close[i] = v * (1 + g)
        else:
            close[i] = v
    return {"days": days, "value": value, "close": close, "turnover": turn, "targets": targets, "infos": infos}


def with_cost(path: dict, cost: float) -> dict:
    """리밸런스 시가에 편도 cost × 매매 비중을 전체 자산에서 뺀다(비중은 그대로이므로 곱셈으로 같다)."""
    f = np.cumprod(1.0 - cost * path["turnover"])
    return {**path, "value": path["value"] * f, "close": path["close"] * f}


# ───────────────────────── 정책 ─────────────────────────
def _raw_time(ranked, sel):
    tw = {r["key"]: r["time_weight"] for r in ranked}
    total = sum(tw[k] for k in sel)
    return {k: tw[k] / total for k in sel}


def trend_by_key(book: S.Book, sig_k: dict) -> dict:
    """규칙 key → 추세 상태(dict). 추세 모집단에 없으면 빠진다."""
    ts = sig_k.get("trend")
    if ts is None:
        return {}
    by = ts.set_index("symbol").to_dict("index")
    return {r["key"]: by[book.ticker[r["key"]]] for r in sig_k["ranked"] if book.ticker[r["key"]] in by}


def fails(kind: str, st: dict | None) -> bool:
    """제외 조건. 상태를 모르면(추세 모집단 밖, 봉 부족) 제외하지 않는다."""
    if st is None:
        return False
    if kind == "T1":   # 상승 배열 관문(종가>50일선>200일선) 실패
        return st["up"] is False
    g = st["grade"]
    if g is None:
        return False
    if kind == "T2":
        return g == "D"
    if kind == "T3":
        return g in ("C", "D")
    raise ValueError(kind)


def make_policy(book: S.Book, sig: dict, variant: str, *, rng=None, drop_counts: dict | None = None,
                half_weeks: set | None = None, param: float | None = None):
    """variant: base | T1a T1b T2a T2b T3a T3b | T4 (param=lambda) | T5 (param=w) | T6 (param=D 비율 문턱)
    | Pa Pb(무작위 제외 대조: drop_counts[day]개를 무작위로) | P6(half_weeks의 주만 반 현금)."""
    tb = {k: trend_by_key(book, s) for k, s in sig.items()}

    def policy(k, day, current):
        s = sig[k]
        ranked = s["ranked"]
        if not ranked:
            return None
        info = {}
        base_sel = S.select(ranked, current)
        tk = tb[k]
        if variant == "base":
            return S.project_caps(_raw_time(ranked, base_sel), book.sector), set(base_sel), info
        if variant[:2] in ("T1", "T2", "T3"):
            kind, mode = variant[:2], variant[2]
            bad = {r["key"] for r in ranked if fails(kind, tk.get(r["key"]))}
            info["dropped"] = [x for x in base_sel if x in bad]
            if mode == "a":
                sel = S.select([r for r in ranked if r["key"] not in bad], current)
                return S.project_caps(_raw_time(ranked, sel), book.sector), set(sel), info
            raw = {x: v for x, v in _raw_time(ranked, base_sel).items() if x not in bad}
            return S.project_caps(raw, book.sector), set(base_sel), info
        if variant in ("Pa", "Pb"):
            m = drop_counts.get(day, 0)
            drop = set(rng.choice(base_sel, size=m, replace=False).tolist()) if m else set()
            info["dropped"] = sorted(drop)
            if variant == "Pa":
                sel = S.select([r for r in ranked if r["key"] not in drop], current)
                return S.project_caps(_raw_time(ranked, sel), book.sector), set(sel), info
            raw = {x: v for x, v in _raw_time(ranked, base_sel).items() if x not in drop}
            return S.project_caps(raw, book.sector), set(base_sel), info
        if variant == "T4":
            raw = _raw_time(ranked, base_sel)
            tilt = {}
            for x in base_sel:
                p = (tk.get(x) or {}).get("trend_pct", np.nan)
                p = 0.5 if not np.isfinite(p) else p
                tilt[x] = raw[x] * (1 + param * (p - 0.5))
            tot = sum(tilt.values())
            return S.project_caps({x: v / tot for x, v in tilt.items()}, book.sector), set(base_sel), info
        if variant == "T5":
            res_pct = pd.Series([r["score"] for r in ranked]).rank(pct=True).to_numpy()
            tp = np.array([(tk.get(r["key"]) or {}).get("trend_pct", np.nan) for r in ranked], float)
            tp = np.where(np.isfinite(tp), tp, 0.5)
            blend = (1 - param) * res_pct + param * tp
            reranked = [ranked[i] for i in np.argsort(-blend, kind="stable")]
            sel = S.select(reranked, current)
            return S.project_caps(_raw_time(ranked, sel), book.sector), set(sel), info
        if variant in ("T6", "P6"):
            tgt = S.project_caps(_raw_time(ranked, base_sel), book.sector)
            half = (s["d_share"] >= param) if variant == "T6" else (day in half_weeks)
            info["half"] = bool(half)
            if half:
                tgt = {x: v * 0.5 for x, v in tgt.items()}
            return tgt, set(base_sel), info
        raise ValueError(variant)

    return policy


def basket_policy(members_by_day: dict, prices: Prices, book: S.Book):
    """같은 비중 바구니(T7): 리밸런스일 시가에 members를 같은 금액으로(그날 시가 없는 종목은 뺌)."""
    def policy(k, day, current):
        if day not in members_by_day:
            return None
        mem = [s for s in members_by_day[day]
               if s in prices.o and np.isfinite(prices.o[s][k]) and prices.o[s][k] > 0]
        if not mem:
            return {}, set(), {"n": 0}
        return {s: 1.0 / len(mem) for s in mem}, set(mem), {"n": len(mem)}
    return policy


# ───────────────────────── 평가 ─────────────────────────
def window_stats(days: list[str], close: np.ndarray, name: str) -> dict:
    """구간 수익 = 구간 마지막 종가 ÷ 구간 시작 전 세션 종가(첫 세션이면 1.0), 낙폭은 그 사이 종가."""
    a, b = C.WINDOWS[name]
    d = np.array(days)
    m = (d >= a) & (d <= b)
    if not m.any():
        return {"ret": None, "mdd": None}
    i0 = int(np.flatnonzero(m)[0])
    start = close[i0 - 1] if i0 > 0 else 1.0
    curve = np.concatenate([[start], close[m]])
    dd = curve / np.maximum.accumulate(curve) - 1
    return {"ret": float(curve[-1] / start - 1), "mdd": float(dd.min())}


def all_windows(days, close) -> dict:
    return {w: window_stats(days, close, w) for w in C.WINDOWS}
