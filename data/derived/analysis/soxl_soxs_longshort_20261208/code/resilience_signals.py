"""회복탄력성 신호 원장(protocol.md §2) — SOXX·QQQ × pre·full, 2025-01-02 ~ 2026-12-07 세션.

판정 논리는 두 연구 코드를 그대로 불러 쓴다(고치지 않는다).
  premarket_recovery_20261204/backtest.py : day_bars, first_dip, recovery, regime, observe, session_windows
  recovery_loss_20261204/backtest.py      : prior_context, loss_warning
두 모듈의 CUTOFF(자료 끝)만 실행 중에 바꾼다(desk_resilience_july_20261208/code/events.py 와 같은 방식).

5분봉은 연속 음봉 숏 연구 캐시(red_run_short_20261207/cache)에서 만든다.
  sip  = sip_5Min_2025a + sip_5Min + sip_5Min_live   (symbol+start 중복은 뒤 파일 우선 = 엔진 _raw 와 같다)
  boats= boats_5Min_2025a + boats_5Min + boats_5Min_live, 그리고 뉴욕 2026-12-06 21:00 이후 야간(20:00~04:00 ET)은
         BOATS 봉이 없으면 SIP 야간 봉으로 채운다(그 뒤 야간 체결은 SIP 에 있다).
  모든 봉은 뉴욕 2026-12-07 20:00 이전에 끝난다(start + 5분 <= CUTOFF).

  py resilience_signals.py        # 원장·월별 요약·검증 → ../results/
"""
from __future__ import annotations

from collections import deque
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import exchange_calendars as xcals  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
RESULTS = OUT / "results"
ANALYSIS = HERE.parents[1]
sys.path.insert(0, str(ANALYSIS))
from premarket_recovery_20261204 import backtest as base  # noqa: E402
from recovery_loss_20261204 import backtest as loss  # noqa: E402

ET = "America/New_York"
STEP = base.STEP
EPS = loss.EPS
SYMS = ("SOXX", "QQQ")
MODES = base.MODES                      # ("full", "pre")
RED = ANALYSIS / "red_run_short_20261207" / "cache"
CUTOFF = pd.Timestamp("2026-12-07 20:00", tz=ET).tz_convert("UTC")      # 12/7 세션 끝
SIP_OVERNIGHT_FROM = pd.Timestamp("2026-12-06 21:00", tz=ET).tz_convert("UTC")
REPLAY_START = "2024-11-04"             # 2024-11-01 세션은 야간 앞부분이 캐시에 없다 → 첫 온전한 세션부터
OUT_START, OUT_END = "2025-01-02", "2026-12-07"
RESEARCH_CUTOFF = base.CUTOFF           # 2026-12-03 17:35 UTC (연구 고정값)
NIGHT_FULL = 96                         # 20:00~04:00 ET 5분봉 수


# ---------------------------------------------------------------- 5분봉
def _read(prefix: str) -> pd.DataFrame:
    parts = [pd.read_parquet(RED / f"{prefix}_5Min{sfx}.parquet") for sfx in ("_2025a", "", "_live")]
    d = pd.concat(parts, ignore_index=True)
    d = d[d.symbol.isin(SYMS)]
    return d.drop_duplicates(["symbol", "start"], keep="last")


def _wall(start: pd.Series) -> pd.Series:
    loc = start.dt.tz_convert(ET)
    return loc.dt.hour * 60 + loc.dt.minute


def load_feeds(cutoff=CUTOFF):
    """base.read_feed 와 같은 모양: {feed: {symbol: DataFrame(index=start, open/high/low/close/...)}}."""
    sip, boats = _read("sip"), _read("boats")
    w = _wall(sip.start)
    sip_night = sip[((w >= 1200) | (w < 240)) & (sip.start >= SIP_OVERNIGHT_FROM)]
    have = set(zip(boats.symbol, boats.start))
    fill = sip_night[[(s, t) not in have for s, t in zip(sip_night.symbol, sip_night.start)]]
    boats = pd.concat([boats, fill], ignore_index=True)
    info = dict(sip_overnight_before_switch=int((((w >= 1200) | (w < 240)) & (sip.start < SIP_OVERNIGHT_FROM)).sum()),
                sip_overnight_filled_into_boats=int(len(fill)),
                sip_overnight_after_switch=int(len(sip_night)))
    feeds = {}
    for name, d in (("sip", sip), ("boats", boats)):
        d = d[d.start + STEP <= cutoff]
        feeds[name] = {sym: g.set_index("start").sort_index() for sym, g in d.groupby("symbol")}
        for sym, g in feeds[name].items():
            assert not g.index.has_duplicates
            info[f"{name}_{sym}_first"] = str(g.index[0])
            info[f"{name}_{sym}_last_end"] = str(g.index[-1] + STEP)
    return feeds, info


# ---------------------------------------------------------------- 원장
def build(feeds, start=REPLAY_START, end=OUT_END, cutoff=CUTOFF):
    """observe(premarket) + prior_context/loss_warning(recovery_loss)를 세션 순서대로 다시 돌린다.
    regime 이력(deque 10)과 prior_context 창(직전 10행)은 start 부터 쌓인다."""
    saved = base.CUTOFF
    base.CUTOFF = cutoff
    try:
        cal = xcals.get_calendar("XNYS")
        days = cal.sessions_in_range(start, end)
        dates = [d.date().isoformat() for d in days]
        hist = {(s, m): deque(maxlen=10) for s in SYMS for m in MODES}
        obs, frames = [], {}
        for day in days:
            windows = base.session_windows(cal, day)
            for sym in SYMS:
                frame = base.day_bars(feeds, sym, windows)
                frames[day.date().isoformat(), sym] = frame
                for mode in MODES:
                    obs.append(base.observe(day, sym, mode, frame, windows, hist[sym, mode]))
        original = pd.DataFrame(obs)
        rows = []
        for (sym, mode), sample in original.groupby(["symbol", "mode"]):
            sample = sample.set_index("date").sort_index()
            assert list(sample.index) == dates
            for i, (date, day) in enumerate(sample.iterrows()):
                nxt = dates[i + 1] if i + 1 < len(dates) else None
                ctx = loss.prior_context(sample.iloc[max(0, i - 10):i])
                eligible = bool(ctx["context"] and day.available and pd.notna(day.dip_at))
                close0 = day.regular_close
                close1 = sample.regular_close.get(nxt) if nxt else None
                row = dict(date=date, symbol=sym, mode=mode, available=bool(day.available),
                           complete=bool(day.complete), history_days=int(day.history_days),
                           rs1=day.regime, rs1_wins=int(day.past_wins), rs1_dips=int(day.past_dips),
                           rs2=bool(ctx["context"]), up=ctx["up"], past_dips=ctx["past_dips"],
                           past_halves=ctx["past_halves"], floor=ctx["floor"],
                           night_bars=int(day.night_bars), pre_bars=int(day.pre_bars),
                           regular_bars=int(day.regular_bars),
                           dip_at=day.get("dip_at"), dip_phase=day.get("phase"), peak=day.get("peak"),
                           dip_close=day.get("dip_close"), confirmed_at=day.get("confirmed_at"),
                           confirm_low=day.get("confirm_low"), confirm_close=day.get("confirm_close"),
                           regained_at=day.get("regained_at"), minutes_to_confirm=day.get("minutes_to_confirm"),
                           held_close=day.get("held_close"), regular_close=close0, next_date=nxt, close1=close1,
                           exit_open=day.exit_open, eligible_rs2=eligible)
                # warn_at: 연구 정의 그대로 RS2(context) 세션에서만. warn_any_*: 같은 함수를 하락이 있는 모든 세션에(RS1 롱의 RL 청산용)
                if day.available and pd.notna(day.dip_at):
                    ev = loss.loss_warning(frames[date, sym], day.dip_at, day.peak, day.dip_close)
                    if ev:
                        row.update(warn_any_at=ev[0], line_any=ev[1], warning_close_any=ev[2])
                        if eligible:
                            at, line, wclose = ev
                            day1 = bool(close0 < line - EPS) if pd.notna(close0) else None
                            day2 = None
                            if day1 is False:
                                day2 = False
                            elif day1 and close1 is not None and pd.notna(close1):
                                day2 = bool(close1 < line - EPS)
                            row.update(warn_at=at, line=line, warning_close=wclose,
                                       lost_after_half=bool(pd.notna(day.confirmed_at) and day.confirmed_at < at),
                                       day1_failed=day1, day2_failed=day2)
                rows.append(row)
    finally:
        base.CUTOFF = saved
    led = pd.DataFrame(rows)
    for c in ("warn_any_at", "line_any", "warning_close_any", "warn_at", "line", "warning_close",
              "lost_after_half", "day1_failed", "day2_failed"):
        if c not in led:
            led[c] = None
    for c in ("dip_at", "confirmed_at", "regained_at", "warn_at", "warn_any_at"):
        led[c] = pd.to_datetime(led[c], utc=True)
    for c in ("held_close", "day1_failed", "day2_failed", "lost_after_half"):
        led[c] = led[c].astype("boolean")
    for c in ("peak", "dip_close", "confirm_low", "confirm_close", "regular_close", "close1", "exit_open",
              "line", "warning_close", "line_any", "warning_close_any", "floor", "minutes_to_confirm"):
        led[c] = pd.to_numeric(led[c], errors="coerce").astype(float)
    led["dip_phase"] = led["dip_phase"].astype("string")
    led["next_date"] = led["next_date"].astype("string")
    assert not led.duplicated(["date", "symbol", "mode"]).any()
    return led.sort_values(["date", "symbol", "mode"]).reset_index(drop=True)


# ---------------------------------------------------------------- 검증
def _diff(a: pd.Series, b: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) \
            and not pd.api.types.is_bool_dtype(a) and not pd.api.types.is_bool_dtype(b):
        a, b = a.astype(float), b.astype(float)
        return ~(np.isclose(a, b, rtol=0, atol=1e-6) | (a.isna() & b.isna()))
    na = a.isna() & b.isna()
    return ~((a.astype(str) == b.astype(str)) | na)


def _norm_bool(s):
    return s.map(lambda v: None if pd.isna(v) else str(bool(v) if not isinstance(v, str) else v == "True"))


def compare(mine: pd.DataFrame, ref: pd.DataFrame, colmap: dict, first="2026-06-02", last="2026-12-02",
            tscols=(), boolcols=()):
    keys = ["date", "symbol", "mode"]
    ref = ref[ref.symbol.isin(SYMS) & ref.date.between(first, last)].copy()
    m = mine[mine.date.between(first, last)].copy()
    for c in tscols:
        ref[c] = pd.to_datetime(ref[c], utc=True)
    both = ref.merge(m, on=keys, suffixes=("_ref", ""), how="outer", indicator=True)
    out = dict(rows_ref=int(len(ref)), rows_mine=int(len(m)), rows_unmatched=int((both._merge != "both").sum()),
               mismatches={}, examples={})
    both = both[both._merge == "both"]
    for rc, mc in colmap.items():
        a = both[rc + "_ref"] if rc + "_ref" in both else both[rc]
        b = both[mc]
        if rc in tscols:
            b = pd.to_datetime(b, utc=True)
            d = ~((a == b) | (a.isna() & b.isna()))
        elif rc in boolcols:
            d = _diff(_norm_bool(a), _norm_bool(b))
        else:
            d = _diff(a, b)
        out["mismatches"][rc] = int(d.sum())
        if d.any():
            out["examples"][rc] = both.loc[d, keys + ([rc + "_ref"] if rc + "_ref" in both else [])
                                           + [mc]].head(5).astype(str).to_dict("records")
    return out


PRE_MAP = {"regime": "rs1", "past_wins": "rs1_wins", "past_dips": "rs1_dips", "history_days": "history_days",
           "available": "available", "complete": "complete", "night_bars": "night_bars", "pre_bars": "pre_bars",
           "regular_bars": "regular_bars", "regular_close": "regular_close", "exit_open": "exit_open",
           "phase": "dip_phase", "dip_at": "dip_at", "peak": "peak", "dip_close": "dip_close",
           "confirmed_at": "confirmed_at", "confirm_low": "confirm_low", "confirm_close": "confirm_close",
           "regained_at": "regained_at", "minutes_to_confirm": "minutes_to_confirm", "held_close": "held_close"}
LOSS_MAP = {"available": "available", "eligible": "eligible_rs2", "dip_at": "dip_at", "dip_phase": "dip_phase",
            "peak": "peak", "close0": "regular_close", "close1": "close1", "up": "up", "past_dips": "past_dips",
            "past_halves": "past_halves", "context": "rs2", "floor": "floor", "warn_at": "warn_at", "line": "line",
            "warning_close": "warning_close", "lost_after_half": "lost_after_half", "day1_failed": "day1_failed",
            "day2_failed": "day2_failed"}
PRE_TS = ("dip_at", "confirmed_at", "regained_at")
LOSS_TS = ("dip_at", "warn_at")
PRE_BOOL = ("available", "complete", "held_close")
LOSS_BOOL = ("available", "eligible", "up", "context", "lost_after_half", "day1_failed", "day2_failed")


def verbatim_check(feeds):
    """연구 코드 replay() 를 손대지 않고(read_feed·CORE 만 바꿔) 이 캐시로 돌려 연구 CSV 전 열과 대조."""
    saved = base.read_feed, base.CORE
    base.read_feed = lambda feed: feeds[feed]
    base.CORE = SYMS
    try:
        pre = base.replay()
        lossled, _ = loss.replay()
    finally:
        base.read_feed, base.CORE = saved
    res = {}
    for name, mine, path, tsc in (("premarket", pre, ANALYSIS / "premarket_recovery_20261204" / "sessions.csv",
                                   ("dip_at", "confirmed_at", "regained_at")),
                                  ("recovery_loss", lossled, ANALYSIS / "recovery_loss_20261204" / "sessions.csv",
                                   ("dip_at", "warn_at", "last_seen_at", "intraday_at", "day1_at", "day2_at"))):
        ref = pd.read_csv(path)
        mine = mine.copy()
        cols = [c for c in ref.columns if c not in ("date", "symbol", "mode")]
        for c in tsc:
            mine[c] = pd.to_datetime(mine[c], utc=True)
        bools = [c for c in cols if ref[c].dropna().astype(str).isin(["True", "False"]).all() and ref[c].notna().any()]
        res[name] = compare(mine, ref, {c: c for c in cols}, tscols=tsc, boolcols=bools)
    return res


def causality_check(feeds, led: pd.DataFrame, n_each=6):
    """자료를 신호 시각에서 실제로 잘라(base.CUTOFF) 다시 만들어도 그 값이 같은지(미래정보 점검).
    (a) 세션 시작(전날 20:00 ET)에서 자르면 rs1·rs2 이름표가 같아야 한다
    (b) dip_at 에서 자르면 dip_at·peak·dip_close, (c) confirmed_at 에서 자르면 confirmed_at, (d) warn_at 에서 자르면 warn_at·line."""
    cal = xcals.get_calendar("XNYS")
    sessions = [d.date().isoformat() for d in cal.sessions_in_range("2024-11-04", OUT_END)]
    pick = []
    for (sym, mode), g in led[led.date >= "2026-01-02"].groupby(["symbol", "mode"]):
        c = g[g.confirmed_at.notna()]
        w = g[g.warn_at.notna()]
        step_c = max(1, len(c) // n_each)
        step_w = max(1, len(w) // 2)
        pick += [r for _, r in c.iloc[::step_c].head(n_each).iterrows()]
        pick += [r for _, r in w.iloc[::step_w].head(2).iterrows()]
    fails, tested = [], 0
    for r in pick:
        i = sessions.index(r.date)
        start = sessions[max(0, i - 25)]
        eve = pd.Timestamp(f"{(pd.Timestamp(r.date) - pd.Timedelta(days=1)).date()} 20:00", tz=ET).tz_convert("UTC")
        cuts = {"labels": (eve, ("rs1", "rs1_wins", "rs1_dips", "rs2", "up", "past_dips", "past_halves")),
                "dip": (r.dip_at, ("dip_at", "peak", "dip_close")),
                "confirm": (r.confirmed_at, ("confirmed_at",))}
        if pd.notna(r.warn_at):
            cuts["warn"] = (r.warn_at, ("warn_at", "line"))
        for name, (cut, cols) in cuts.items():
            sub = build(feeds, start=start, end=r.date, cutoff=cut)
            s = sub[(sub.date == r.date) & (sub.symbol == r.symbol) & (sub["mode"] == r["mode"])].iloc[0]
            tested += 1
            for col in cols:
                x, y = s[col], r[col]
                same = (pd.isna(x) and pd.isna(y)) or (x == y) or (
                    isinstance(x, float) and isinstance(y, float) and abs(x - y) < 1e-9)
                if not same:
                    fails.append(dict(date=r.date, symbol=r.symbol, mode=r["mode"], cut=name, col=col,
                                      truncated=str(x), full=str(y)))
    return dict(rows=len(pick), truncated_rebuilds=tested, failures=fails)


# ---------------------------------------------------------------- 월별
def monthly(led: pd.DataFrame) -> pd.DataFrame:
    d = led.copy()
    d["month"] = d.date.str[:7]
    dip = d.dip_at.notna() & d.available
    conf = d.confirmed_at.notna() & d.available
    d["rs1_strong"] = d.rs1.eq("strong")
    d["rs1_weak"] = d.rs1.eq("weak")
    d["rs1_waiting"] = d.rs1.eq("waiting")
    d["dip"] = dip
    d["confirmed"] = conf
    d["lc_rs1"] = d.rs1_strong & conf
    d["lc_rs2"] = d.rs2 & conf
    d["lb_rs1"] = d.rs1_strong & dip
    d["lb_rs2"] = d.rs2 & dip
    d["warn_rs2"] = d.warn_at.notna()
    d["warn_any"] = d.warn_any_at.notna()
    d["night_cov"] = d.night_bars / NIGHT_FULL
    g = d.groupby(["month", "symbol", "mode"])
    out = g.agg(sessions=("date", "size"), available=("available", "sum"), rs1_strong=("rs1_strong", "sum"),
                rs1_weak=("rs1_weak", "sum"), rs1_waiting=("rs1_waiting", "sum"), rs2_true=("rs2", "sum"),
                dip_days=("dip", "sum"), confirmed_days=("confirmed", "sum"), lc_rs1=("lc_rs1", "sum"),
                lc_rs2=("lc_rs2", "sum"), lb_rs1=("lb_rs1", "sum"), lb_rs2=("lb_rs2", "sum"),
                warn_rs2=("warn_rs2", "sum"), warn_any=("warn_any", "sum"),
                night_bar_coverage=("night_cov", "mean")).reset_index()
    out["available_rate"] = out.available / out.sessions
    out.loc[out["mode"] == "pre", "night_bar_coverage"] = np.nan     # pre 모드는 야간을 쓰지 않는다
    out["sparse_overnight_flag"] = (out["mode"] == "full") & (out.night_bar_coverage < 0.5)
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    feeds, feedinfo = load_feeds(CUTOFF)

    # (1) 연구 출발점(2026-06-02, 이력 0)에서 다시 돌려 연구 CSV 와 대조
    fresh = build(feeds, start="2026-06-02", end=OUT_END, cutoff=CUTOFF)
    pre_ref = pd.read_csv(ANALYSIS / "premarket_recovery_20261204" / "sessions.csv")
    loss_ref = pd.read_csv(ANALYSIS / "recovery_loss_20261204" / "sessions.csv")
    v_pre = compare(fresh, pre_ref, PRE_MAP, tscols=PRE_TS, boolcols=PRE_BOOL)
    v_loss = compare(fresh, loss_ref, LOSS_MAP, tscols=LOSS_TS, boolcols=LOSS_BOOL)
    verbatim = verbatim_check(feeds)

    # 본 원장: 2024-11-04 부터 이력을 쌓고 2025-01-02 ~ 2026-12-07 만 남긴다
    full = build(feeds, start=REPLAY_START, end=OUT_END, cutoff=CUTOFF)
    led = full[full.date.between(OUT_START, OUT_END)].reset_index(drop=True)
    led.to_parquet(RESULTS / "resilience_days.parquet", index=False)

    # (2) 긴 이력 vs 연구(새 이력) 이름표 차이
    keys = ["date", "symbol", "mode"]
    a = fresh[fresh.date.between("2026-06-02", "2026-12-02")].set_index(keys)
    b = led[led.date.between("2026-06-02", "2026-12-02")].set_index(keys).loc[a.index]
    lab = {}
    for col in ("rs1", "rs2", "warn_at", "day1_failed", "day2_failed", "dip_at", "confirmed_at"):
        d = _diff(a[col].astype(object), b[col].astype(object))
        dd = d[d]
        lab[col] = dict(n=int(d.sum()), dates=sorted({k[0] for k in dd.index}),
                        last_date=max((k[0] for k in dd.index), default=None),
                        by_symbol_mode={f"{s}|{m}": int(v) for (s, m), v in
                                        dd.groupby(level=["symbol", "mode"]).size().items()})
    lab_detail = []
    for col in ("rs1", "rs2"):
        d = _diff(a[col].astype(object), b[col].astype(object))
        for k in d[d].index:
            lab_detail.append(dict(col=col, date=k[0], symbol=k[1], mode=k[2], research=str(a.at[k, col]),
                                   production=str(b.at[k, col]), research_history_days=int(a.at[k, "history_days"])))

    # 겹치는 기간 main vs live 값 차이(정보)
    ov = {}
    for pre_ in ("sip", "boats"):
        m_ = pd.read_parquet(RED / f"{pre_}_5Min.parquet")
        l_ = pd.read_parquet(RED / f"{pre_}_5Min_live.parquet")
        m_, l_ = m_[m_.symbol.isin(SYMS)], l_[l_.symbol.isin(SYMS)]
        j = m_.merge(l_, on=["symbol", "start"], suffixes=("_m", "_l"))
        diffc = sum(~np.isclose(j[c + "_m"], j[c + "_l"], atol=1e-9) for c in ("open", "high", "low", "close")) > 0
        ov[pre_] = dict(overlap=int(len(j)), ohlc_differs=int(diffc.sum()))

    causal = causality_check(feeds, full)
    print("causality:", causal["rows"], causal["truncated_rebuilds"], "failures", len(causal["failures"]))

    # 월별
    mon = monthly(led)
    yearly = {}
    for (y, s, m), g in mon.assign(year=mon.month.str[:4]).groupby(["year", "symbol", "mode"]):
        yearly[f"{y}|{s}|{m}"] = {k: int(g[k].sum()) for k in ("sessions", "available", "rs1_strong", "rs2_true",
                                                                 "dip_days", "lc_rs1", "lc_rs2", "lb_rs1", "lb_rs2",
                                                                 "warn_rs2", "warn_any")}
    sparse = mon[mon.sparse_overnight_flag][["month", "symbol", "night_bar_coverage"]]
    mon.to_csv(RESULTS / "resilience_monthly.csv", index=False, float_format="%.4f")

    notes = [
        "rs1 = premarket backtest.observe 의 regime(직전 완료 10세션 deque, 미완료 세션은 쌓지 않음). 판정용 deque 는 2024-11-04 세션부터 쌓았다(2024-11-01 세션은 BOATS 야간 앞부분이 캐시에 없어 뺐다; 2025-01-02 이후 이름표에는 영향 없음: 10세션 창).",
        "rs2 = recovery_loss prior_context(직전 10행: 같은 종목·모드의 observe 행)['context'].",
        "warn_at/line/warning_close/day1_failed/day2_failed 는 연구 정의 그대로 RS2(context) & available & 하락 세션에서만 채웠다(protocol §2 'RS2 세션에서'). RS1 롱의 RL 청산에 쓰도록 같은 loss_warning 을 하락이 있는 모든 available 세션에 돌린 warn_any_at/line_any/warning_close_any 를 따로 두었다(사후가 아니라 정의 확장 열; RL 이 어느 열을 쓸지는 다음 단계가 정한다).",
        "day2_failed 는 다음 세션 종가가 필요하다(다음 세션 종가 시각에야 안다). 12/7 행은 다음 세션 자료가 없어 None.",
        "04:00 ET 첫 SIP 봉은 연구 코드대로 원값을 쓴다(엔진 base5 의 04:00 봉 보정은 신호 원장에 적용하지 않음).",
        "5분봉 중복은 엔진 _raw 와 같이 뒤 파일(live) 우선. BOATS 에 없는 2026-12-06 21:00 ET 이후 야간 봉만 SIP 에서 채움.",
        "타임스탬프는 모두 봉 끝 시각(UTC). 예: dip_at = 하락 봉 start + 5분.",
        "exit_open = 신호 종목의 한국 23:55 5분봉 시가(연구의 수동 청산 시각, 참고용).",
    ]
    val = dict(cutoff=str(CUTOFF), feed_info=feedinfo, main_vs_live_overlap=ov,
               fresh_replay_vs_research=dict(premarket=v_pre, recovery_loss=v_loss),
               verbatim_research_code_on_this_cache=verbatim,
               long_history_vs_research=dict(compared_rows=int(len(a)), columns=lab, label_diffs=lab_detail,
                                             why="연구는 2026-06-02 에 빈 이력으로 시작해 첫 10세션(6/2~6/15)은 "
                                                 "regime 이 len(history)<10 이라 'waiting', prior_context 는 직전 10행이 "
                                                 "없어 context=False. 긴 이력(2024-11-04~)은 그 10세션에 실제 이름표를 준다. "
                                                 "warn_at·day1/day2 차이는 그 때문에 RS2 가 켜진 6/2·6/4·6/5 세션에서만 생긴다. "
                                                 "6/16 이후는 같은 입력이라 0건."),
               causality=causal, yearly=yearly,
               sparse_overnight_months=sparse.to_dict("records"),
               ledger_rows=int(len(led)), ledger_sessions=int(led.date.nunique()),
               ledger_first=led.date.min(), ledger_last=led.date.max(), notes=notes)
    (RESULTS / "resilience_validation.json").write_text(json.dumps(val, indent=2, ensure_ascii=False, default=str),
                                                        encoding="utf-8")
    print(json.dumps({k: val[k] for k in ("feed_info", "main_vs_live_overlap", "ledger_rows", "ledger_sessions",
                                         "ledger_first", "ledger_last")}, indent=1, default=str))
    print("fresh premarket:", v_pre["rows_ref"], v_pre["rows_mine"], v_pre["rows_unmatched"],
          {k: v for k, v in v_pre["mismatches"].items() if v})
    print("fresh loss:", v_loss["rows_ref"], v_loss["rows_mine"], v_loss["rows_unmatched"],
          {k: v for k, v in v_loss["mismatches"].items() if v})
    for k, v in verbatim.items():
        print("verbatim", k, v["rows_ref"], v["rows_unmatched"], {c: n for c, n in v["mismatches"].items() if n})
    print("long vs research:", {c: (x["n"], x["last_date"]) for c, x in lab.items()})


if __name__ == "__main__":
    main()
