"""급등락 순위·추가 하락 확률 기준표 (SOXL·SOXS, 2026-12-04). 정의는 ../BRIEF.md.

실행(저장소 루트에서):
  py data/derived/analysis/move_odds_20261204/code/fetch.py          # 1분봉 받기(Alpaca, 15분 지연)
  py data/derived/analysis/move_odds_20261204/code/odds.py build     # 기준표·검증 → results/, move_odds.pine 기준표 갱신
  py data/derived/analysis/move_odds_20261204/code/odds.py now SOXS  # 마지막 봉 기준 지표 값(트레이딩뷰 표와 대조)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOP = HERE.parent
CACHE = TOP / "cache"
RESULTS = TOP / "results"
PINE = TOP / "move_odds.pine"
ET = "America/New_York"
NS_MIN = 60_000_000_000

SYMBOLS = ("SOXL", "SOXS")
WINDOWS = (60, 120, 240)
FWD = 240                                    # 결과를 보는 최대 앞 구간(분)
GRID = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 30)   # 조건 칸 |r| ≥ g%
CDF_X = tuple([x / 2 for x in range(0, 21)] + list(range(11, 21)) + list(range(22, 41, 2)))  # 순위 격자 |r| %
MIN_DAYS = 20                                # v2: 5 → 20(방법 검토 권고, 5~9일 칸이 확인 구간 꼬리 행의 6~7%를 예측했다)
FIRST_K = 0.03
METRICS = ("n_days", "dn3_60", "up3_60", "dn5_240", "up5_240", "lower_240",
           "upfirst3_240", "neither3_240", "mae_240", "mfe_240")
MEAN_COLS = ("dn3_60", "up3_60", "dn5_240", "up5_240", "lower_240", "upfirst3_240", "neither3_240")
MEDIAN_COLS = ("mae_240", "mfe_240")
BINARY = ("dn3_60", "up3_60", "dn5_240", "up5_240", "lower_240", "upfirst3_240")
DIRECTION = ("upfirst3_240", "lower_240")
TAIL_ABS = 0.05                              # 검증 '꼬리 행' |r_w| ≥ 5%


# ---------------------------------------------------------------- 자료·특징
def load(sym: str) -> pd.DataFrame:
    d = pd.read_parquet(CACHE / f"{sym}.parquet").sort_index()
    if d.index.tz is None:
        raise ValueError(f"{sym}: 시각대 없는 인덱스")
    return d[~d.index.duplicated()]


def _sparse(a: np.ndarray, fn) -> list[np.ndarray]:
    st, j = [a], 1
    while (1 << j) <= len(a):
        prev, half = st[-1], 1 << (j - 1)
        st.append(fn(prev[:-half], prev[half:]))
        j += 1
    return st


def _query(st, fn, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """닫힌 구간 [lo, hi]의 fn(최소·최대). lo ≤ hi."""
    k = np.floor(np.log2(hi - lo + 1)).astype(np.int64)
    out = np.empty(len(lo))
    for kk in np.unique(k):
        m = k == kk
        lv = st[kk]
        out[m] = fn(lv[lo[m]], lv[hi[m] - (1 << kk) + 1])
    return out


def _first_hit(st, fn, better, lo: np.ndarray, hi: np.ndarray, target: np.ndarray) -> np.ndarray:
    """[lo, hi] 안에서 처음으로 target에 닿는 봉 번호, 없으면 큰 수."""
    big = np.iinfo(np.int64).max
    res = np.full(len(lo), big, dtype=np.int64)
    hit = better(_query(st, fn, lo, hi), target)
    idx = np.flatnonzero(hit)
    a, b, base, tg = lo[idx].copy(), hi[idx].copy(), lo[idx], target[idx]
    while True:
        act = a < b
        if not act.any():
            break
        mid = (a + b) // 2
        good = better(_query(st, fn, base, mid), tg)
        b = np.where(act & good, mid, b)
        a = np.where(act & ~good, mid + 1, a)
    res[idx] = a
    return res


def features(d: pd.DataFrame) -> pd.DataFrame:
    """행 = 1분봉 t. r{w}는 t 봉 종가까지로 계산한다(그때 알 수 있는 값).
    결과는 v2(2026-12-04, 검증 뒤 변경): 같은 날 다음 봉 시가 E에 들어간다고 보고(1분 지연),
    다음 봉 시작 te부터 H분 동안 시작한 봉들 [te, te+H)로 잰다. v1은 t 봉 종가 진입이라 첫 1분 되돌림이 섞였다."""
    idx = d.index.tz_convert(ET)
    t = idx.as_unit("ns").asi8
    local = idx.tz_localize(None)
    day0 = local.normalize()
    sess_end = (day0 + pd.Timedelta(hours=20)).tz_localize(ET).as_unit("ns").asi8
    o = d["Open"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    h = d["High"].to_numpy(float)
    lo_ = d["Low"].to_numpy(float)
    n = len(t)
    pos = np.arange(n)
    day = (local.year * 10000 + local.month * 100 + local.day).to_numpy()
    out = pd.DataFrame({"t": t, "day": day, "hour_et": local.hour + local.minute / 60, "c": c})
    for w in WINDOWS:
        a = np.searchsorted(t, t - w * NS_MIN, side="right") - 1
        r = np.full(n, np.nan)
        ok = a >= 0
        r[ok] = c[ok] / c[a[ok]] - 1
        out[f"r{w}"] = r
        if w == 240:
            out["anchor_same_day"] = ok & (day[np.maximum(a, 0)] == day)
    nx = np.minimum(pos + 1, n - 1)
    has_next = (pos + 1 < n) & (day[nx] == day)
    te = t[nx]
    E = o[nx]
    out["ok"] = has_next & (te + FWD * NS_MIN <= sess_end) & (te + FWD * NS_MIN <= t[-1])
    out["entry"] = E

    st_lo, st_hi = _sparse(lo_, np.minimum), _sparse(h, np.maximum)
    big = np.iinfo(np.int64).max
    for H in (60, 240):
        e = np.maximum(np.searchsorted(t, te + H * NS_MIN, side="left") - 1, nx)   # [nx, e]: 시작 < te+H
        mn = _query(st_lo, np.minimum, nx, e)
        mx = _query(st_hi, np.maximum, nx, e)
        ret = c[e] / E - 1
        out[f"ret_{H}"] = ret
        out[f"mae_{H}"] = np.minimum(mn / E - 1, 0.0)
        out[f"mfe_{H}"] = np.maximum(mx / E - 1, 0.0)
        out[f"lower_{H}"] = np.where(ret < 0, 1.0, np.where(ret > 0, 0.0, 0.5))
        for k in (3, 5):
            out[f"dn{k}_{H}"] = (mn <= E * (1 - k / 100)).astype(float)
            out[f"up{k}_{H}"] = (mx >= E * (1 + k / 100)).astype(float)
        if H == 240:
            ju = _first_hit(st_hi, np.maximum, np.greater_equal, nx, e, E * (1 + FIRST_K))
            jd = _first_hit(st_lo, np.minimum, np.less_equal, nx, e, E * (1 - FIRST_K))
            neither = (ju == big) & (jd == big)
            uf = np.where(ju < jd, 1.0, np.where(jd < ju, 0.0, 0.5))
            uf[neither] = np.nan
            out["upfirst3_240"] = uf
            out["neither3_240"] = neither.astype(float)
    return out


# ---------------------------------------------------------------- 기준표
def period_mask(f: pd.DataFrame, start: int, end: int) -> np.ndarray:
    return ((f["day"] >= start) & (f["day"] <= end)).to_numpy()


def cell_stats(rows: pd.DataFrame) -> dict:
    """v2: 행(분) 가중 — 칸에 든 분마다 한 표. 날 수는 셈·불확실성용으로만 쓴다.
    v1의 '날마다 평균 → 날 평균'은 칸에 머문 분 수가 미래 가격에 달려 있어(빨리 반등한 날은 몇 분만 머물고 다 이김)
    무작위 걸음에서도 급락 뒤 '+3% 먼저'가 65~70%로 나왔다(방법 검토, 2026-12-04)."""
    if rows.empty:
        return {m: (0 if m == "n_days" else None) for m in METRICS}
    res: dict = {"n_days": int(rows["day"].nunique()), "n_rows": int(len(rows))}
    for m in MEAN_COLS:
        v = rows[m].mean()
        res[m] = None if pd.isna(v) else float(v)
    for m in MEDIAN_COLS:
        v = rows[m].median()
        res[m] = None if pd.isna(v) else float(v)
    return res


def build_table(f: pd.DataFrame, mask: np.ndarray) -> dict:
    """mask(기간) 안에서 창마다 순위 격자·조건 칸·평소를 만든다."""
    tab = {}
    for w in WINDOWS:
        r = f[f"r{w}"].to_numpy()
        valid = mask & ~np.isnan(r)
        rv = r[valid]
        cdf_dn = [float(np.mean(rv <= -x / 100)) for x in CDF_X]
        cdf_up = [float(np.mean(rv >= x / 100)) for x in CDF_X]
        use = valid & f["ok"].to_numpy()
        fu = f[use]
        ru = r[use]
        cells = {"dn": [], "up": []}
        for g in GRID:
            cells["dn"].append(cell_stats(fu[ru <= -g / 100]))
            cells["up"].append(cell_stats(fu[ru >= g / 100]))
        days_dn = [int(f.loc[valid & (r <= -g / 100), "day"].nunique()) for g in GRID]
        days_up = [int(f.loc[valid & (r >= g / 100), "day"].nunique()) for g in GRID]
        tab[w] = {"n_minutes": int(valid.sum()), "n_days_total": int(f.loc[valid, "day"].nunique()),
                  "cdf_dn": cdf_dn, "cdf_up": cdf_up, "cells": cells, "base": cell_stats(fu),
                  "days_reached_dn": days_dn, "days_reached_up": days_up}
    return tab


def pick(table_w: dict, r: float) -> tuple[str, int]:
    """지표와 같은 칸 고르기: |r| ≥ g이고 날 수 ≥ MIN_DAYS인 가장 극단 칸. (쪽, 칸 번호) — 없으면 ('base', -1)."""
    if np.isnan(r):
        return "base", -1
    side = "dn" if r < 0 else "up"
    a = abs(r) * 100
    best = -1
    for i, g in enumerate(GRID):
        if a >= g and table_w["cells"][side][i]["n_days"] >= MIN_DAYS:
            best = i
    return (side, best) if best >= 0 else ("base", -1)


def tail_prob(cdf: list[float], a: float) -> tuple[float, bool]:
    """순위 격자 보간(로그 선형). a = |r|×100. (확률, 격자 끝을 넘었는지)."""
    xs = CDF_X
    if a >= xs[-1]:
        return cdf[-1], True
    i = max(j for j in range(len(xs)) if xs[j] <= a)
    p0, p1 = cdf[i], cdf[i + 1]
    u = (a - xs[i]) / (xs[i + 1] - xs[i])
    if p0 > 0 and p1 > 0:
        return float(np.exp(np.log(p0) + u * (np.log(p1) - np.log(p0)))), False
    return float(p0 + u * (p1 - p0)), False


# ---------------------------------------------------------------- 검증
def _predict(table_w: dict, r: np.ndarray, metric: str) -> np.ndarray:
    base = table_w["base"][metric]
    pred = np.full(len(r), np.nan if base is None else base)
    for side, sel in (("dn", r < 0), ("up", r >= 0)):
        a = np.abs(r) * 100
        best = np.full(len(r), -1)
        for i, g in enumerate(GRID):
            if table_w["cells"][side][i]["n_days"] >= MIN_DAYS:
                best[sel & (a >= g)] = i
        for i in range(len(GRID)):
            v = table_w["cells"][side][i][metric]
            if v is not None:
                pred[sel & (best == i)] = v
    return pred


def _row_mean(x: np.ndarray) -> float:
    ok = ~np.isnan(x)
    return float(x[ok].mean()) if ok.any() else float("nan")


def brier(f: pd.DataFrame, test: np.ndarray, train_tab: dict, w: int, metric: str, tail) -> dict:
    """행 가중 Brier(v2; v1의 날 가중은 칸 통계와 같은 미래 의존 가중이 있었다).
    tail: False(전체 행) | True(|r| ≥ 5%) | 'dn'(r ≤ −5%) | 'up'(r ≥ +5%)."""
    r = f[f"r{w}"].to_numpy()
    m = test & f["ok"].to_numpy() & ~np.isnan(r)
    if tail is True:
        m &= np.abs(r) >= TAIL_ABS
    elif tail == "dn":
        m &= r <= -TAIL_ABS
    elif tail == "up":
        m &= r >= TAIL_ABS
    y = f[metric].to_numpy()[m]
    days = f["day"].to_numpy()[m]
    tw = train_tab[w]
    p_tab = _predict(tw, r[m], metric)
    p_base = np.full(len(y), np.nan if tw["base"][metric] is None else tw["base"][metric])
    b_tab = _row_mean((p_tab - y) ** 2)
    b_base = _row_mean((p_base - y) ** 2)
    bss = None if not np.isfinite(b_tab) or not b_base else 1 - b_tab / b_base
    return {"n_days": int(len(np.unique(days[~np.isnan(y)]))), "brier_table": b_tab, "brier_base": b_base,
            "bss": bss, "obs": _row_mean(y), "pred": _row_mean(p_tab)}


def month_bounds(y: int, m: int) -> tuple[int, int]:
    s = pd.Timestamp(year=y, month=m, day=1)
    e = s + pd.offsets.MonthEnd(0)
    return int(s.strftime("%Y%m%d")), int(e.strftime("%Y%m%d"))


def validate(f: pd.DataFrame, last_day: int, recent_start: int) -> dict:
    res: dict = {"split": {}, "monthly": {}, "recent_quarter": {}}
    tr = build_table(f, period_mask(f, 20260101, 20260630))
    te = period_mask(f, 20260701, last_day)
    for w in WINDOWS:
        res["split"][w] = {m: {"all": brier(f, te, tr, w, m, False), "tail": brier(f, te, tr, w, m, True),
                               "tail_dn": brier(f, te, tr, w, m, "dn"), "tail_up": brier(f, te, tr, w, m, "up")}
                           for m in BINARY}
    # 이동 전방: 직전 3개월(rolling)·연초부터(expanding) 표 → 그 달
    last_m = int(str(last_day)[4:6])
    for mo in range(2, last_m + 1):
        s, e = month_bounds(2026, mo)
        te_m = period_mask(f, s, min(e, last_day))
        if f.loc[te_m, "day"].nunique() < 10:          # 날이 10일 못 되는 달(12월 3일치)은 싣지 않는다
            continue
        out = {}
        for kind, start in (("expanding", 20260101),
                            ("rolling3", int((pd.Timestamp(str(s)) - pd.DateOffset(months=3)).strftime("%Y%m%d")))):
            if kind == "rolling3" and mo < 4:
                continue
            prev_end = int((pd.Timestamp(str(s)) - pd.Timedelta(days=1)).strftime("%Y%m%d"))
            tab = build_table(f, period_mask(f, start, prev_end))
            out[kind] = {w: {m: {"all": brier(f, te_m, tab, w, m, False)["bss"],
                                 "tail": brier(f, te_m, tab, w, m, True)}
                             for m in BINARY} for w in (240,)}
        res["monthly"][f"2026-{mo:02d}"] = out
    # 최근 분기: 지표의 '최근 3개월'과 같은 시작일 이전 2026으로 만든 표 → 그 시작일~최신
    prev = int((pd.Timestamp(str(recent_start)) - pd.Timedelta(days=1)).strftime("%Y%m%d"))
    tab = build_table(f, period_mask(f, 20260101, prev))
    te_q = period_mask(f, recent_start, last_day)
    for w in WINDOWS:
        res["recent_quarter"][w] = {m: {"all": brier(f, te_q, tab, w, m, False), "tail": brier(f, te_q, tab, w, m, True),
                                        "tail_dn": brier(f, te_q, tab, w, m, "dn"), "tail_up": brier(f, te_q, tab, w, m, "up")}
                                    for m in BINARY}
    return res


# ---------------------------------------------------------------- 사건 단위 대조(주 판정)·무작위 걸음 대조
EVENT_CONDS = (("dn", 5), ("dn", 10), ("up", 5), ("up", 10))
EVENT_METRICS = ("upfirst3_240", "lower_240", "ret_240", "dn3_60", "up3_60", "dn5_240", "up5_240")


def _cluster_boot(diff: np.ndarray, cluster: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    """주(週) 묶음 부트스트랩: 차이 평균의 95% 구간과 양쪽 p."""
    uniq, inv = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq))
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[draws].sum(1) / np.maximum(cnts[draws].sum(1), 1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(min(p, 1.0))


def events(f: pd.DataFrame, pers: dict, n_boot: int = 5000, seed: int = 0) -> dict:
    """하루 한 사건: ok 행 중 r240이 처음 문턱을 넘은 분(다음 봉 시가 진입). 대조 = 같은 기간 다른 날의 같은 ET 분.
    주 판정 근거다(방법 검토가 낸 사건 검사를 저장소 코드로 옮김)."""
    rng = np.random.default_rng(seed)
    r = f["r240"].to_numpy()
    day = f["day"].to_numpy()
    mod = np.rint(f["hour_et"].to_numpy() * 60).astype(int)
    week = pd.to_datetime(pd.Series(day).astype(str)).dt.strftime("%G%V").astype(int).to_numpy()
    same = f["anchor_same_day"].to_numpy()
    out = {}
    for per, (a, b) in pers.items():
        pm = period_mask(f, a, b) & f["ok"].to_numpy() & ~np.isnan(r)
        res = {}
        for side, g in EVENT_CONDS:
            idx = np.flatnonzero(pm & ((r <= -g / 100) if side == "dn" else (r >= g / 100)))
            if len(idx) == 0:
                continue
            _, first = np.unique(day[idx], return_index=True)
            ev = idx[first]
            cell = {"n_events": int(len(ev)), "n_same_session_anchor": int(same[ev].sum())}
            for m in EVENT_METRICS:
                y = f[m].to_numpy()
                okm = pm & ~np.isnan(y)
                s = np.bincount(mod[okm], weights=y[okm], minlength=1440)
                c = np.bincount(mod[okm], minlength=1440)
                ye, me = y[ev], mod[ev]
                own = ~np.isnan(ye)
                n_ctrl = c[me] - own
                ctrl = (s[me] - np.where(own, ye, 0.0)) / np.maximum(n_ctrl, 1)
                v = own & (n_ctrl > 0)
                diff = ye[v] - ctrl[v]
                lo, hi, p = _cluster_boot(diff, week[ev][v], n_boot, rng) if v.sum() > 2 else (None, None, None)
                cell[m] = {"n": int(v.sum()), "event": float(ye[v].mean()) if v.any() else None,
                           "control": float(ctrl[v].mean()) if v.any() else None,
                           "diff": float(diff.mean()) if v.any() else None, "ci95": [lo, hi], "p": p}
                if m in ("upfirst3_240", "ret_240"):
                    for key, sel in (("same_session", same[ev]), ("prev_session", ~same[ev])):
                        vv = v & sel
                        cell[m][key] = {"n": int(vv.sum()),
                                        "event": float(ye[vv].mean()) if vv.any() else None,
                                        "control": float(ctrl[vv].mean()) if vv.any() else None}
            res[f"{side}{g}"] = cell
        out[per] = res
    return out


def null_bars(d: pd.DataFrame, seed: int) -> pd.DataFrame:
    """무작위 걸음 대조 자료: 날마다 1분 로그수익(첫 봉 밤사이 움직임 제외)을 평균을 빼고 복원 추출로 섞는다.
    봉 모양(고가·저가·시가 비율)은 수익과 함께 옮긴다. 미래가 과거와 독립이므로 맞는 계산이면 방향 지표가 평소와 같아야 한다."""
    rng = np.random.default_rng(seed)
    idx = d.index.tz_convert(ET)
    day = idx.tz_localize(None).normalize().asi8
    c = d["Close"].to_numpy(float)
    cp = np.r_[c[0], c[:-1]]
    lr, oo = np.log(c / cp), np.log(d["Open"].to_numpy(float) / cp)
    hh, ll = np.log(d["High"].to_numpy(float) / c), np.log(d["Low"].to_numpy(float) / c)
    first = np.r_[True, day[1:] != day[:-1]]
    lr2, oo2, hh2, ll2 = lr.copy(), oo.copy(), hh.copy(), ll.copy()
    starts = np.flatnonzero(first)
    ends = np.r_[starts[1:], len(c)]
    for s, e in zip(starts, ends):
        p = np.arange(s + 1, e)
        if len(p) < 2:
            continue
        pick_ = rng.choice(p, size=len(p), replace=True)
        mu = lr[p].mean()
        lr2[p], oo2[p] = lr[pick_] - mu, oo[pick_] - mu
        hh2[p], ll2[p] = hh[pick_], ll[pick_]
    c2 = c[0] * np.exp(np.cumsum(np.r_[0.0, lr2[1:]]))
    cp2 = np.r_[c2[0], c2[:-1]]
    return pd.DataFrame({"Open": cp2 * np.exp(oo2), "High": c2 * np.exp(hh2), "Low": c2 * np.exp(ll2), "Close": c2},
                        index=d.index)


def null_check(d: pd.DataFrame, last_day: int, seeds=(1, 2)) -> dict:
    out = {}
    for sd in seeds:
        f = features(null_bars(d, sd))
        tw = build_table(f, period_mask(f, 20260101, last_day))[240]
        pick_ = {"base": tw["base"]}
        for side, g in EVENT_CONDS:
            pick_[f"{side}{g}"] = tw["cells"][side][GRID.index(g)]
        out[f"seed{sd}"] = {k: {m: v.get(m) for m in ("n_days", "upfirst3_240", "lower_240", "dn3_60", "up3_60")}
                            for k, v in pick_.items()}
    return out


# ---------------------------------------------------------------- 지표 기준표 쓰기
def _fmt(v, nd=4) -> str:
    """Pine float 리터럴(항상 소수점 — int만 든 array.from이 array<int>가 되는 것을 막는다).
    빈 값은 −999.0(Pine array.from의 na 형 추론을 피한다)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-999.0"
    s = f"{float(v):.{max(nd, 1)}f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return "0.0" if s == "-0.0" else s


def _pine_array(name: str, vals: list[str], chunk: int = 400) -> str:
    parts = [vals[i:i + chunk] for i in range(0, len(vals), chunk)]
    lines = [f"f_{name}() =>", f"    a = array.from({', '.join(parts[0])})"]
    for p in parts[1:]:
        lines.append(f"    a.concat(array.from({', '.join(p)}))")
    lines += ["    a", f"var array<float> {name} = f_{name}()"]
    return "\n".join(lines)


def pine_block(tables: dict, meta: dict) -> str:
    """CELLS[s][p][w][side][g][m], BASE[s][p][w][m], CDF[s][p][w][side][x], NDAYS[s][p]."""
    cells, base, cdf, nd = [], [], [], []
    for sym in SYMBOLS:
        for per in ("y2026", "recent"):
            tab = tables[sym][per]
            nd.append(_fmt(tab[240]["n_days_total"], 0))
            for w in WINDOWS:
                tw = tab[w]
                for side in ("dn", "up"):
                    for cell in tw["cells"][side]:
                        cells += [_fmt(cell[m]) for m in METRICS]
                    cdf += [_fmt(p, 7) for p in tw[f"cdf_{side}"]]
                base += [_fmt(tw["base"][m]) for m in METRICS]
    head = [
        f"// 자동 생성: code/odds.py build ({meta['built']}). 손으로 고치지 않는다.",
        f"// 2026 전체 {meta['y2026'][0]}~{meta['y2026'][1]}, 최근 3개월 {meta['recent'][0]}~{meta['recent'][1]}",
        f"REF_2026 = \"{meta['y2026'][0][5:]}~{meta['y2026'][1][5:]}\"",
        f"REF_RECENT = \"{meta['recent'][0][5:]}~{meta['recent'][1][5:]}\"",
        f"MIN_DAYS = {MIN_DAYS}",
        f"var array<float> GRID = array.from({', '.join(str(float(g)) for g in GRID)})",
        f"var array<float> CDFX = array.from({', '.join(str(float(x)) for x in CDF_X)})",
        f"var array<float> NDAYS = array.from({', '.join(nd)})",
    ]
    return "\n".join(head + [_pine_array("CELLS", cells), _pine_array("BASE", base), _pine_array("CDF", cdf)])


def write_pine(block: str) -> None:
    src = PINE.read_text(encoding="utf-8")
    a, b = "// <<기준표 시작>>", "// <<기준표 끝>>"
    i, j = src.index(a) + len(a), src.index(b)
    PINE.write_text(src[:i] + "\n" + block + "\n" + src[j:], encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- 실행
def ymd(day: int) -> str:
    s = str(day)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def periods(last_day: int) -> dict:
    recent_start = int((pd.Timestamp(str(last_day)) - pd.DateOffset(months=3) + pd.Timedelta(days=1)).strftime("%Y%m%d"))
    return {"y2026": (20260101, last_day), "recent": (recent_start, last_day),
            "y2025": (20250101, 20251231), "h1": (20260101, 20260630), "h2": (20260701, last_day)}


def build() -> None:
    RESULTS.mkdir(exist_ok=True)
    tables, valid, meta, evs, nulls = {}, {}, {}, {}, {}
    for sym in SYMBOLS:
        d = load(sym)
        f = features(d)
        last_day = int(f["day"].iloc[-1])
        pers = periods(last_day)
        tables[sym] = {name: build_table(f, period_mask(f, *rng)) for name, rng in pers.items()}
        valid[sym] = validate(f, last_day, pers["recent"][0])
        evs[sym] = events(f, pers)
        nulls[sym] = null_check(d, last_day)
        meta[sym] = {"first_bar": str(pd.Timestamp(int(f["t"].iloc[0]), tz="UTC").tz_convert(ET)),
                     "last_bar": str(pd.Timestamp(int(f["t"].iloc[-1]), tz="UTC").tz_convert(ET)),
                     "periods": {k: [ymd(a), ymd(b)] for k, (a, b) in pers.items()}}
        print(sym, meta[sym]["last_bar"], flush=True)
    built = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d %H:%M KST")
    pm = meta[SYMBOLS[0]]["periods"]
    common = {"built": built, "y2026": pm["y2026"], "recent": pm["recent"]}
    payload = {"meta": {**common, "symbols": meta, "grid": GRID, "cdf_x": CDF_X, "metrics": METRICS,
                        "min_days": MIN_DAYS, "windows": WINDOWS}, "tables": tables}
    (RESULTS / "tables.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (RESULTS / "validation.json").write_text(json.dumps(valid, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (RESULTS / "events.json").write_text(json.dumps(evs, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (RESULTS / "null.json").write_text(json.dumps(nulls, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    write_pine(pine_block(tables, common))
    print("기준표·검증·지표 갱신", built)


def now(sym: str) -> None:
    f = features(load(sym))
    payload = json.loads((RESULTS / "tables.json").read_text(encoding="utf-8"))
    last = f.iloc[-1]
    print(sym, pd.Timestamp(int(last["t"]), tz="UTC").tz_convert("Asia/Seoul"), "종가", last["c"])
    for w in WINDOWS:
        r = float(last[f"r{w}"])
        for per in ("y2026", "recent"):
            tw = payload["tables"][sym][per][str(w)]
            side = "dn" if r < 0 else "up"
            p, over = tail_prob(tw[f"cdf_{side}"], abs(r) * 100)
            ps, gi = pick(tw, r)
            cell = tw["base"] if gi < 0 else tw["cells"][ps][gi]
            label = "평소" if gi < 0 else f"{'≤ -' if ps == 'dn' else '≥ +'}{GRID[gi]}%"
            shown = {m: (round(cell[m], 3) if isinstance(cell[m], float) else cell[m]) for m in METRICS}
            print(f"  {w}분 {per}: r {r * 100:+.2f}%  순위 {'하락' if side == 'dn' else '상승'} 상위 "
                  f"{'≤' if over else ''}{p * 100:.3g}%  칸 {label}  {shown}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build()
    elif cmd == "now":
        now(sys.argv[2].upper() if len(sys.argv) > 2 else "SOXS")
    else:
        sys.exit("build | now <SYM>")
