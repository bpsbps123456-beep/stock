
"""Retest prior-confirmed EMA entries and the RTH-only deferred zone order."""
import os
from pathlib import Path
import sys
import tempfile
from itertools import product

import numpy as np
import pandas as pd

from account import NS_MIN, Order, stamp, is_awake, eval_window, summarize, compound
from download import ANALYSIS, CANDS, CAL, SIP, AI, TREND, ET, COLS, trend_symbols, hybrid_symbols

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "gbrc_p2_shock_numba"))
from numba import njit
DIP = ANALYSIS / "dip_reason" / "code"
sys.path[:0] = [str(DIP / "support"), str(DIP)]
import events
import defer_zone as original
from zone40 import cluster, N, KEEP
from defer_zone_port import alloc

EMA_ID = "ema60-equity-3pct-deviation"
HYBRID_ID = "ema60-rth-second-support"
EMA_KEYS = [(g, x, 0, 0) for g, x in product((.025, .03, .035), (65, 70, 75))]
HY_KEYS = [(g, 70, k, life) for g, k, life in product((.015, .02, .025), (1, 2, 3), (4, 1))]
EMA_BASE, HY_BASE = (.03, 70, 0, 0), (.02, 70, 2, 4)
SCHEDULE = CAL.schedule.copy()
SCHEDULE.index = SCHEDULE.index.date
CLOSE_NS = SCHEDULE["close"].dt.as_unit("ns").astype("int64").to_dict()

EMA_RULE = "3분 EMA60 직전 값 대비 −3%에 닿을 때 min(시가, 지정가)에 사고 RSI14>70 다음 봉 시가 또는 매수 뒤 첫 한국 08시 이후 첫 봉 시가에 판다. 전일 정규장 +7% 이상이면 그날 정규장 신규 매수 제외."
HY_RULE = "같은 이격 매매에서 EMA60−2%를 쓰고, 정규장 신호일 때 P 아래 두 번째 확정 40분 지지 구역 하단에 장 마감까지 지정가를 둔다. 프리·애프터 신호는 기존 P에 매수하고 대기 주문도 한 자리를 점유한다."


def config(key):
    g, x, k, life = key
    return dict(gap=g, rsi=x, **(dict(support_rank=k, order_life="Lr" if life == 4 else "L1") if k else {}))


def aggregate(raw, mins, offset="0h"):
    return raw.resample(f"{mins}min", origin="start_day", offset=offset).agg(
        dict(Open="first", High="max", Low="min", Close="last", Volume="sum")).dropna(subset=["Close"])


def read_sip(sym, half=False):
    if half:
        paths = [SIP / "alp1m_2026h1" / f"{sym}.parquet", SIP / "alp1m" / f"{sym}.parquet"]
        first, last = "2025-12-15", "2026-07-01"
    else:
        paths = []
        for src, label in (("alp1m", "summer"), ("alp1m_2026q4", "fall"), ("", "tail")):
            old = SIP / src / f"{sym}.parquet"
            paths.append(old if src and old.exists() else AI / label / f"{sym}.parquet")
        first, last = "2026-06-15", "2026-12-10"
    valid = [p for p in paths if p.exists()]
    pieces = [pd.read_parquet(p, columns=COLS) for p in valid]
    if not pieces:
        raise FileNotFoundError(sym)
    raw = pd.concat(pieces).sort_index(kind="stable")
    raw.index = raw.index.tz_convert(ET)
    raw = raw[~raw.index.duplicated(keep="last")].loc[first:last]
    return raw[(raw.High > 0) & (raw.Low > 0)], valid


def zones_40(raw):
    # Original source constructs 40-minute bars from 5-minute bars.
    b = aggregate(raw, 40, offset="4h")
    hi, lo = b.High.to_numpy(), b.Low.to_numpy()
    h = np.lib.stride_tricks.sliding_window_view(hi, 2*N + 1)
    l = np.lib.stride_tricks.sliding_window_view(lo, 2*N + 1)
    high = (h[:, N] == h.max(axis=1)) & (h[:, :N] < h[:, N, None]).all(axis=1)
    low = (l[:, N] == l.min(axis=1)) & (l[:, :N] > l[:, N, None]).all(axis=1)
    idx, typ = np.nonzero(np.c_[low, high])
    idx = idx + N
    prices = np.where(typ == 0, lo[idx], hi[idx])
    confirmed = b.index.as_unit("ns").asi8[idx + N] + 40 * NS_MIN
    sets = [cluster(prices[max(0, k-KEEP):k], idx[max(0, k-KEEP):k]) for k in range(len(idx)+1)]
    width = max(1, max(map(len, sets)))
    zl, zh = np.full((len(sets), width), np.inf), np.full((len(sets), width), np.inf)
    for k, zs in enumerate(sets):
        if zs:
            zl[k, :len(zs)], zh[k, :len(zs)] = np.asarray(zs)[:, :2].T
    return confirmed, zl, zh


def make_arrays(raw, mins=3, source=False, daily=None, with_zone=True):
    d = events.prep(aggregate(raw, mins), 60 if mins == 3 else 36, 14 if mins == 3 else 9)
    et = d.index
    tk = et.as_unit("ns").asi8
    sess_close = np.array([CLOSE_NS.get(day, 0) for day in et.date], dtype=np.int64)
    reg = (d["mod"].to_numpy() >= 570) & (tk < sess_close)
    if source:
        reg = d.ses.to_numpy() == "정규"
        sess_close = tk + (960 - d["mod"].to_numpy(dtype=np.int64)) * NS_MIN
    kst = et.tz_convert("Asia/Seoul")
    eight = (kst.normalize() + pd.Timedelta(hours=8)).as_unit("ns").asi8
    deadline = eight + (tk >= eight) * 24 * 60 * NS_MIN
    if daily is None:
        di = d.loc[reg].groupby("date")["c"].last()
    else:
        di = daily
    first_day = pd.Timestamp(et[0].date())
    last_day = pd.Timestamp(et[-1].date())
    calendar = CAL.sessions_in_range(first_day, last_day).date if not source else di.index
    prev_r = di.reindex(calendar).pct_change(fill_method=None).shift(1)
    hot = reg & pd.Index(et.date).isin(prev_r[prev_r >= .07].index)
    if with_zone:
        conf, zl, zh = zones_40(raw)
        sid = np.searchsorted(conf, tk, side="right")
    else:
        zl = zh = np.full((1, 1), np.inf)
        sid = np.zeros(len(tk), dtype=np.int64)
    marks = d.loc[reg].groupby("date")["c"].last()
    mark = (np.asarray([CLOSE_NS.get(day, 0) for day in marks.index], dtype=np.int64), marks.to_numpy())
    return (d.o.to_numpy(), d.l.to_numpy(), d.r.to_numpy(), d.ema.to_numpy(), tk, deadline, reg, hot,
            sess_close, sid, zl, zh, is_awake(tk), is_awake(tk + mins * NS_MIN), mins * NS_MIN), mark


@njit
def signals(o, lo, r, ema, tk, dead, reg, hot, close_at, sid, zl, zh, awake, awake_close, step,
            gap, rsi, rank, life, restrict, symbol_state):
    """All valid signal outcomes; the global allocator selects only available slots."""
    n = len(tk)
    halt = np.iinfo(np.int64).max
    found = []
    block_through = -1
    for i in range(61, n):
        if i <= block_through or hot[i]:
            continue
        defer = rank > 0 and reg[i]
        if restrict and not (awake_close[i] if defer else awake[i]):
            continue
        level = ema[i-1] * (1-gap)
        if lo[i] > level:
            continue
        p = min(o[i], level)
        f = i
        acq = tk[i]
        if defer:
            target = original._target(p, zl[sid[i]], zh[sid[i]], rank, 0, False)
            if not symbol_state:
                acq += step
            if life == 4 and acq >= close_at[i]:
                continue
            if not np.isfinite(target) and not symbol_state:
                continue
            f = -1
            release = close_at[i] if life == 4 else halt
            j = i + 1
            while j < n:
                if life == 4 and (not reg[j] or tk[j] >= close_at[i]):
                    release = min(release, tk[j])
                    break
                if life == 1 and (r[j-1] > rsi or tk[j] >= dead[i]):
                    release = tk[j]
                    break
                if lo[j] <= target:
                    f = j
                    break
                j += 1
            if f < 0:
                if symbol_state:
                    block_through = j
                if np.isfinite(target) and release > acq:
                    found.append((acq, -1, release, 0.0, 0.0, 0))
                continue
            p = min(o[f], target)
        en = tk[f]
        j = f + 1
        why = 0
        while j < n:
            if not why and r[j-1] > rsi:
                why = 1
            if not why and tk[j] >= dead[f]:
                why = 2
            if why and (not restrict or awake[j]):
                break
            j += 1
        if symbol_state:
            block_through = j
        if j < n:
            found.append((acq, en, tk[j], p, o[j], why))
        else:
            found.append((acq, en, halt, p, 0.0, 3))
    return found


def generate(sym, args, key, restrict=False, source=False):
    return [Order(sym, acq, en, rel, cost, sale, ("취소", "RSI", "08시", "미청산")[why])
            for acq, en, rel, cost, sale, why in signals(*args, *key, restrict, source)]


def sort_orders(rows):
    for group in rows.values():
        group.sort(key=lambda x: (x.signal, x.symbol))


def yahoo_reference(y_syms, h_syms):
    """Same saved Yahoo panel when available; reproduce the original per-symbol and K2 tests."""
    outputs, paths = {}, {"trend": set(), "hybrid": set()}
    cases = [
        ("trend_early", y_syms, EMA_BASE, 5, "2026-07-20", "2026-09-09", "trend"),
        ("trend_late", y_syms, EMA_BASE, 3, "2026-09-09", "2026-10-10", "trend"),
        ("hybrid_early", h_syms, HY_BASE, 5, "2026-07-21", "2026-09-09", "hybrid"),
        ("hybrid_late", h_syms, HY_BASE, 3, "2026-09-10", "2026-10-07", "hybrid"),
    ]
    for label, syms, key, mins, first, stop, typ in cases:
        out = []
        for s in syms:
            src = [TREND / f"{k}_{s}.parquet" for k in ("5m", "1m", "1d")]
            paths[typ].update(src if typ == "hybrid" else [src[mins == 3], src[2]])
            bar = pd.read_parquet(src[mins == 3])
            close = pd.read_parquet(src[2]).Close
            close.index = pd.to_datetime(close.index).date
            a, _ = make_arrays(bar, mins, source=True, daily=close, with_zone=False)
            if typ == "hybrid":
                zone = original.zone_sets(str(TREND), s)
                sid = np.searchsorted(zone["conf"], a[4], side="right")
                a = (*a[:9], sid, zone["ZLO"], zone["ZHI"], *a[12:])
            out.extend(t for t in generate(s, a, key, source=True) if stamp(first) <= t.signal < stamp(stop)
                       and t.release < np.iinfo(np.int64).max)
        out.sort(key=lambda t: (t.signal, t.symbol))
        trade = [t for t in out if t.entry >= 0]
        summary = {"individual_trades": len(trade), "individual_mean": float(np.mean([t.ret for t in trade])),
                   "one_slot_same_panel": eval_window(out, first, stop)}
        if typ == "hybrid":
            acq = np.array([t.signal for t in out])
            rel = np.array([t.release for t in out])
            returns = np.array([t.ret if t.entry >= 0 else 0.0 for t in out])
            filled = np.array([t.entry >= 0 for t in out])
            samples = []
            for seed in range(50):
                rng = np.random.default_rng(seed)
                order = np.lexsort((rng.random(len(out)), acq))
                took = alloc(order, acq, rel, 2) & filled
                samples.append([took.sum(), returns[took].sum()/2, compound(returns[took]/2)])
            summary.update(zip(("k2_mean_trades", "k2_simple_cum", "k2_compound"), np.mean(samples, axis=0).tolist()))
        outputs[label] = summary
        print(label, summary["individual_trades"], summary["individual_mean"], flush=True)
    return outputs, paths


def h1_reference(y_syms, h_syms):
    hr = {EMA_ID: [], HYBRID_ID: []}
    seen = {EMA_ID: 0, HYBRID_ID: 0}
    paths = {EMA_ID: set(), HYBRID_ID: set()}
    for s in sorted(y_syms | h_syms):
        if not (SIP / "alp1m_2026h1" / f"{s}.parquet").exists():
            continue
        raw, used = read_sip(s, half=True)
        if raw.empty:
            continue
        args, _ = make_arrays(raw, with_zone=s in h_syms)
        for id_, universe, key in ((EMA_ID, y_syms, EMA_BASE), (HYBRID_ID, h_syms, HY_BASE)):
            if s in universe:
                seen[id_] += 1
                hr[id_].extend(generate(s, args, key))
                paths[id_].update(used)
    sort_orders(hr)
    return ({k: dict(symbols=seen[k], metrics=eval_window(v, "2026-01-01", "2026-07-01"))
             for k, v in hr.items()}, paths)


def run():
    y_syms, h_syms = set(trend_symbols()), set(hybrid_symbols())
    assert len(y_syms) == 136 and len(h_syms) == 137
    panels = {EMA_ID: {k: [] for k in EMA_KEYS}, HYBRID_ID: {k: [] for k in HY_KEYS}}
    restricted, marks = {EMA_ID: [], HYBRID_ID: []}, {}
    paths = {EMA_ID: set(), HYBRID_ID: {CANDS / "p2_shock_code" / "historical_137.json"}}
    derived_end, missing = {}, []
    for s in sorted(y_syms | h_syms):
        raw, used = read_sip(s)
        if raw.empty:
            missing.append(s)
            continue
        args, marks[s] = make_arrays(raw, with_zone=s in h_syms)
        derived_end[s] = raw.index[-1].date().isoformat()
        for id_, univ, base in ((EMA_ID, y_syms, EMA_BASE), (HYBRID_ID, h_syms, HY_BASE)):
            if s in univ:
                paths[id_].update(used)
                for k in panels[id_]:
                    panels[id_][k].extend(generate(s, args, k))
                restricted[id_].extend(generate(s, args, base, restrict=True))
    yahoo, era_paths = yahoo_reference(y_syms, h_syms)
    h1, h1_paths = h1_reference(y_syms, h_syms)
    sort_orders(restricted)
    results = []
    for id_, kind, base, src, rule, reference in (
        (EMA_ID, "trend", EMA_BASE, "trend_zones", EMA_RULE, {"late_individual_mean": .0206}),
        (HYBRID_ID, "hybrid", HY_BASE, "dip_reason", HY_RULE,
         {"late_k2_trades": 95, "late_k2_simple": .752, "late_k2_compound": 1.111, "late_k2_marked_mdd": -.058}),
    ):
        rows = panels[id_]
        sort_orders(rows)
        kst = eval_window(restricted[id_], marks=marks)
        dates = {s: d for s, d in derived_end.items() if s in (y_syms if id_ == EMA_ID else h_syms)}
        no_tail = {s: d for s, d in dates.items() if d < "2026-12-10"}
        notes = [
            "본값은 SIP 1분→3분, 04~20 ET, 한 자리 복리다. 동시 신호는 티커 순서, 보유·대기 중 신호는 건너뛰고 이후 신호는 다시 평가한다.",
            "기준은 원래 세션 전체를 포함한다. 실행판은 한국 08~24시 주문과 첫 깨어 있는 시가 청산이며 정규장 지정가는 장 마감까지 유지한다.",
            "3분봉 안의 터치 순서는 알 수 없어 속행 가능한 주문을 시각과 티커로 정렬했다. 장외 저가의 지정가 체결과 그 수량은 체결 자료로 확인해야 한다.",
            "월·분기 기준은 실제 본구간 청산 ET 날짜다. 전방은 구간마다 빈 계좌에서 시작하며 선택은 9/30 00:00 ET 전 청산만 썼다.",
        ]
        if id_ == EMA_ID:
            notes.append("원 창은 Yahoo 종목별 평균이며 앞 5분 근사·뒤 정확 3분이다. 재시험은 전 기간 SIP 정확 3분과 한 자리로 평가했다.")
        else:
            notes.extend([
                "원 묶음 K2는 앞뒤 창별 Yahoo 자료·무작위 우선순위 50회와 수익/2 단순합이다. 원 scratch 캐시가 없어 같은 종목의 trend_zones Yahoo 창을 사용했다.",
                "정규장 지정가는 신호 봉 마감 이후에만 체결할 수 있다. 구역이 없으면 주문을 내지 않고, 있는 미체결 주문은 취소까지 현금을 점유한다.",
            ])
        paths[id_].update(era_paths[kind] | h1_paths[id_])
        result, trades = summarize(
            id_, f"data/derived/analysis/{src}", rule, base, {k: config(k) for k in rows},
            rows, marks, paths[id_], notes,
            dict(full_rule=False, restricted_metrics=kst,
                 detail="프리·자정 전 주문. 08시 청산과 깨어 있는 RSI 다음 봉 시가만 직접 가능. 수면 중 RSI는 첫 깨어 있는 봉 시가에 이월."),
            dict(original_report=reference, saved_yahoo={k: v for k, v in yahoo.items() if k.startswith(kind)},
                 matching_sip_window=eval_window(rows[base], "2026-09-09" if kind == "trend" else "2026-09-10",
                                                 "2026-10-10" if kind == "trend" else "2026-10-07")),
            "Alpaca SIP 1분봉; 기존 Yahoo Finance 원 연구 대조", auxiliary=dict(missing=missing, no_tail=no_tail),
            half_year=h1[id_],
        )
        results.append(result)
        print(id_, len(trades), result["baseline_rule_metrics"]["cum"], flush=True)
    return results
