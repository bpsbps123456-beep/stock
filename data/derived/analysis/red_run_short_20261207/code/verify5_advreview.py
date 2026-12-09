"""verify5 적대적 코드 검토(advreview): r1_soxs.pine 의 Pine 고유 위험을 연구 자료로 잰다 (2026-12-09).

r1_soxs.pine 과 r1_pine_port.py 는 고치지 않는다. 이 파일은 포트와 같은 처리 순서를 계측판으로 다시 돌려
(1) 기준선이 포트와 거래 단위로 같은지, (2) Pine 에 하드코딩된 휴장·반일장 목록과 deadlineOf 가 엔진 C1 과 같은지,
(3) 신호 알림이 '매수'라고 말하지만 실제 매수가 없는 경우, (4) 04:00 봉 480분 규칙의 영향, (5) 다른 종목 하위 봉이
차트 봉 공백에서 빠지는 가설의 영향, (6) 대전제 경계 민감도, (7) 차트·하위 봉 이력 필요량을 센다.
출력: ../results/verify5_advreview.json
"""
import json
import re
import sys
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import r1_pine_port as P  # noqa: E402

ET = "America/New_York"
MIN = 60_000_000_000
P5, P40 = 5 * MIN, 40 * MIN
PINE = HERE.parent / "r1_soxs.pine"
OUT = E.RESULTS / "verify5_advreview.json"
CUT = pd.Timestamp("2026-12-07 20:00", tz=ET).value
START_T = P.START_T


# ---------------------------------------------------------------- Pine 달력(파일에서 그대로 읽음)
def pine_lists():
    src = PINE.read_text(encoding="utf-8")
    hol = [int(x) for x in re.search(r"HOL\s*=\s*array\.from\(([^)]*)\)", src).group(1).split(",")]
    half = [int(x) for x in re.search(r"HALF\s*=\s*array\.from\(([^)]*)\)", src).group(1).split(",")]
    return set(hol), set(half)


HOL, HALF = pine_lists()
XCAL = xcals.get_calendar("XNYS", start="2024-01-01", end="2028-01-31")
XS = XCAL.schedule
X_DAYS = XS.index.values.astype("datetime64[D]")
X_CLOSES = pd.DatetimeIndex(XS["close"]).as_unit("ns").asi8


def ymd_int(d):
    return d.year * 10000 + d.month * 100 + d.day


def calendar_check():
    wd = pd.bdate_range("2024-01-01", "2027-12-31")
    sess = set(pd.DatetimeIndex(XS.index).date)
    x_hol = {ymd_int(d) for d in wd.date if d not in sess}
    cl = pd.DatetimeIndex(XS["close"]).tz_convert(ET)
    x_half = {ymd_int(d.date()) for d, c in zip(XS.index, cl) if c.hour != 16 and d.year <= 2027}
    return {"pine_hol_n": len(HOL), "xnys_hol_2024_2027_n": len(x_hol),
            "hol_missing_in_pine": sorted(x_hol - HOL), "hol_extra_in_pine": sorted(HOL - x_hol),
            "pine_half_n": len(HALF), "xnys_half_n": len(x_half),
            "half_missing_in_pine": sorted(x_half - HALF), "half_extra_in_pine": sorted(HALF - x_half)}


# Pine 거래일 목록(주말·HOL 제외, 2028년은 주말만) → deadlineOf 벡터판
_PD = pd.bdate_range("2024-01-01", "2028-03-31")
_PD = _PD[[ymd_int(d) not in HOL for d in _PD.date]]
PINE_DAYS = _PD.values.astype("datetime64[D]")
PINE_CLOSE = np.array([pd.Timestamp(f"{d.date()} {13 if ymd_int(d.date()) in HALF else 16}:00", tz=ET).value
                       for d in _PD], dtype=np.int64)


def pine_deadline_vec(t, n=1):
    """Pine deadlineOf(tEntry, n): ET 날짜가 거래일이고 그날 종가 > t 면 그날, 아니면 다음 거래일. 그 뒤 n 거래일."""
    t = np.asarray(t, np.int64)
    loc = pd.DatetimeIndex(t, tz="UTC").tz_convert(ET)
    d = loc.tz_localize(None).normalize().values.astype("datetime64[D]")
    idx = np.searchsorted(PINE_DAYS, d, side="left")
    is_td = PINE_DAYS[idx] == d
    start = np.where(is_td & (PINE_CLOSE[idx] > t), idx, np.where(is_td, idx + 1, idx))
    return PINE_CLOSE[start + n]


def engine_deadline_vec(t, n=1):
    """engine.deadlines() 'C<n>': sd = 첫 XNYS 거래일 ≥ date(ET t + 4h), base = sd + (t ≥ 그날 종가 − 5분), 종가[base+n].
    엔진은 sd 날짜가 거래일이 아닌 5분봉(휴장 전야 야간 등)을 버리므로 own=False 는 비교에서 뺀다."""
    t = np.asarray(t, np.int64)
    loc = pd.DatetimeIndex(t, tz="UTC").tz_convert(ET)
    key = (loc + pd.Timedelta(hours=4)).tz_localize(None).normalize().values.astype("datetime64[D]")
    sd = np.searchsorted(X_DAYS, key)
    own = X_DAYS[np.clip(sd, 0, len(X_DAYS) - 1)] == key
    base = sd + (t >= X_CLOSES[np.clip(sd, 0, len(X_CLOSES) - 1)] - 5 * MIN)
    return np.where(own, X_CLOSES[np.clip(base + n, 0, len(X_CLOSES) - 1)], -1), own


def kst_vec(t):
    h = (np.asarray(t, np.int64) // (60 * MIN)) % 24
    return (h >= 23) | (h < 15)


def deadline_check():
    out = {}
    # (a) 합성 5분 격자 2026-01-01 ~ 2027-12-20 (Pine 목록이 유효한 끝까지)
    grid = np.arange(pd.Timestamp("2026-01-01", tz="UTC").value, pd.Timestamp("2027-12-20", tz="UTC").value, P5)
    pe = pine_deadline_vec(grid)
    ee, own = engine_deadline_vec(grid)
    k = kst_vec(grid)
    wk = pd.DatetimeIndex(grid, tz="UTC").tz_convert(ET).dayofweek.to_numpy() < 5
    m = own & (pe != ee)
    loc = pd.DatetimeIndex(grid[m], tz="UTC").tz_convert(ET)
    out["synthetic_grid"] = {
        "points_compared(own)": int(own.sum()), "mismatch_all": int(m.sum()), "mismatch_kst": int((m & k).sum()),
        "mismatch_non_kst": int((m & ~k).sum()),
        "mismatch_et_minute_of_day_values": sorted({int(x) for x in (loc.hour * 60 + loc.minute)}),
        "examples": [str(x) for x in loc[:6]],
        "own_false_weekday_points": int((~own & wk).sum()),
    }
    # (b) 실제 SOXS 5분봉 시작 시각(연구 live 세계, 2026)
    S = E.base5("SOXS")
    t = S["t"][(S["t"] >= START_T) & (S["t"] < CUT)]
    pe, (ee, own) = pine_deadline_vec(t), engine_deadline_vec(t)
    k = kst_vec(t)
    m = own & (pe != ee)
    out["soxs_bars_2026"] = {"bars": int(len(t)), "mismatch_all": int(m.sum()), "mismatch_kst": int((m & k).sum()),
                             "examples_et": [str(x) for x in pd.DatetimeIndex(t[m][:5], tz="UTC").tz_convert(ET)]}
    return out


# ---------------------------------------------------------------- 계측 시뮬레이션(포트와 같은 순서)
def drop_filter(L, S, mode):
    """가설: 다른 종목(SOXL) 하위 봉 중 차트(SOXS) 봉이 없는 구간의 봉은 배열에 안 들어온다."""
    if mode is None:
        return L
    size = {"5m": 5, "40m": 40, "60m": 60}[mode]
    key_s = set((S["t"] - (S["wall"] % size) * MIN).tolist())
    kl = L["t"] - (L["wall"] % size) * MIN
    keep = np.array([x in key_s for x in kl.tolist()])
    return {k: v[keep] for k, v in L.items()}


def sim(session="24h", kst_only=True, gap_rule=True, deadline="xcals", drop=None, use_reg=True, k_run=2,
        start_t=START_T, premise=None):
    premise = premise or P.soxx_premise_fn()
    L, S = P.bars5("SOXL", session), P.bars5("SOXS", session)
    L = drop_filter(L, S, drop)
    nL, nS = len(L["t"]), len(S["t"])
    i = j = 0
    b_start = None
    bO = bC = None
    run = 0
    pend = None          # 신호 기록(dict) — Pine pendSig
    pend_bump = False
    in_pos = False
    ePx = eT = dlT = None
    free_at = 0
    prevLC = prevSC = None
    prevLT = prevST = None
    trades, sigs, cur = [], [], None
    last_exit = None

    def dl_fn(t):
        if deadline == "pine_list":
            return int(pine_deadline_vec([t], 1)[0])
        return P.deadline_of(t, 1)

    def finalize(o, c, run_in, t_end):
        r = run_in + 1 if c < o else 0
        ok = r == k_run and (not use_reg or premise(t_end)) and (not kst_only or P.is_kst(t_end))
        return r, ok

    def new_sig(t_end):
        nonlocal pend, pend_bump
        if pend is not None:
            pend["outcome"] = "overwritten"
        pend = dict(t_sig=t_end, in_pos_at_sig=in_pos, outcome="pending")
        sigs.append(pend)
        pend_bump = False

    while i < nL or j < nS:
        tl = L["t"][i] if i < nL else None
        ts = S["t"][j] if j < nS else None
        use_l = tl is not None and (ts is None or tl <= ts)
        tau = int(tl if use_l else ts)
        if b_start is not None and tau >= b_start + P40:
            t_end = b_start + P40
            run, ok = finalize(bO, bC, run, t_end)
            b_start = None
            if ok:
                new_sig(t_end)
        if use_l:
            o, c, wl = float(L["o"][i]), float(L["c"][i]), int(L["wall"][i])
            if wl == 240 and prevLC is not None:
                o = prevLC if (not gap_rule or tau - prevLT <= 480 * MIN) else c
            bs = tau - (wl % 40) * MIN
            if b_start is None:
                b_start, bO = bs, o
            bC = c
            prevLC, prevLT = c, tau
            i += 1
            if tau + P5 >= b_start + P40:
                t_end = b_start + P40
                run, ok = finalize(bO, bC, run, t_end)
                b_start = None
                if ok:
                    new_sig(t_end)
        else:
            o, h, l, c = (float(S[x][j]) for x in ("o", "h", "l", "c"))
            ws = int(S["wall"][j])
            if ws == 240 and prevSC is not None:
                o = prevSC if (not gap_rule or tau - prevST <= 480 * MIN) else c
                h, l = max(o, c), min(o, c)
            if in_pos and tau >= dlT:
                px = o if tau == dlT else prevSC
                cur.update(exit_t=dlT, exit_px=px, ret=px / ePx - 1, how="LOC", exit_bar=tau)
                trades.append(cur)
                in_pos = False
                free_at = dlT
                last_exit = (tau, "LOC")
            if in_pos and tau > eT:
                stop, tgt = ePx * 0.95, ePx * 1.05
                px = how = None
                if l <= stop:
                    px, how = min(o, stop), "SL"
                elif h >= tgt * 1.0002:
                    px, how = max(o, tgt), "TP"
                if px is not None:
                    cur.update(exit_t=tau, exit_px=px, ret=px / ePx - 1, how=how, exit_bar=tau)
                    trades.append(cur)
                    in_pos = False
                    free_at = tau + P5
                    last_exit = (tau, how)
            if pend is not None and tau >= pend["t_sig"]:
                if ws == 240 and not pend_bump:
                    pend_bump = True
                else:
                    ps = pend["t_sig"]
                    if tau - ps > 15 * MIN:
                        pend["outcome"] = "no_soxs_bar_within_15min"
                    elif kst_only and not P.is_kst(tau):
                        pend["outcome"] = "entry_bar_not_kst"
                    elif in_pos:
                        pend["outcome"] = "blocked_in_position"
                    elif tau < free_at:
                        pend["outcome"] = "blocked_exit_same_bar"
                    elif tau < start_t:
                        pend["outcome"] = "before_start"
                    else:
                        in_pos = True
                        ePx, eT = o, tau
                        dlT = dl_fn(tau)
                        same_bar_loc = last_exit is not None and last_exit[0] == tau and last_exit[1] == "LOC"
                        cur = dict(sig_t=ps, entry_t=tau, entry_px=o, dl=dlT, entry_on_deadline_bar=same_bar_loc)
                        pend["outcome"] = "entered"
                    pend, pend_bump = None, False
            prevSC, prevST = c, tau
            j += 1
    df = pd.DataFrame(trades)
    return df, pd.DataFrame(sigs), (cur if in_pos else None)


def summarize(df):
    if df is None or len(df) == 0:
        return {"n": 0}
    r = df["ret"].to_numpy()
    eq = np.cumprod(1 + r)
    return {"n": int(len(r)), "cum_pct": round(float(eq[-1] - 1) * 100, 2), "win": round(float((r > 0).mean()), 4)}


def diff_trades(a, b):
    ka = set(zip(a.entry_t.astype(np.int64), np.round(a.ret, 9)))
    kb = set(zip(b.entry_t.astype(np.int64), np.round(b.ret, 9)))
    return {"only_base": len(ka - kb), "only_variant": len(kb - ka)}


# ---------------------------------------------------------------- 대전제 민감도
def premise_sensitivity(base_trades, sigs):
    c = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXX"].dropna()
    dates = pd.Index(c.index).astype(str).str[:10]
    v = c.to_numpy(float)
    ema = E.ema(v, 20)
    known = np.array([P.close_of_date(d) or pd.Timestamp(f"{d} 16:00", tz=ET).value for d in dates], np.int64)
    marg = v / ema - 1

    def m_at(t):
        jj = np.searchsorted(known, np.asarray(t, np.int64), side="right") - 1
        return marg[jj]

    tm = m_at(base_trades.sig_t.to_numpy())
    out = {"trades": int(len(tm))}
    for th in (0.001, 0.0025, 0.005):
        out[f"trades_abs_margin_lt_{th*100:g}pct"] = int((np.abs(tm) < th).sum())
    out["trades_min_abs_margin_pct"] = round(float(np.abs(tm).min()) * 100, 4)
    # 다른 자료원(연구 SIP 마지막 정규장 5분봉 종가)으로 만든 EMA20 과 '아래' 판정이 갈리는 날
    d = E.daily("SOXX")
    sd_dates = E.calendar()[0][d["sd"].to_numpy()].astype(str)
    sip = pd.Series(d["close"].to_numpy(), index=sd_dates)
    yf = pd.Series(v, index=dates)
    common = sip.index.intersection(yf.index)
    yf_ema = pd.Series(ema, index=dates).loc[common]
    sip_c = sip.loc[common]
    sip_ema = pd.Series(E.ema(sip_c.to_numpy(), 20), index=common)   # SIP 자료는 2025-06부터라 예열 짧음
    in26 = common[common >= "2026-01-02"]
    below_yf = (yf.loc[in26] < yf_ema.loc[in26])
    below_sip = (sip_c.loc[in26] < sip_ema.loc[in26])
    flip = in26[below_yf.to_numpy() != below_sip.to_numpy()]
    out["close_diff_sip_vs_yf_2026_median_abs_pct"] = round(float((sip_c.loc[in26] / yf.loc[in26] - 1).abs().median()) * 100, 4)
    out["close_diff_sip_vs_yf_2026_max_abs_pct"] = round(float((sip_c.loc[in26] / yf.loc[in26] - 1).abs().max()) * 100, 4)
    out["days_2026"] = int(len(in26))
    out["days_below_flag_differs_sip_vs_yf"] = [str(x) for x in flip]
    # 갈리는 날이 대전제 일인 거래 수
    jj = np.searchsorted(known, base_trades.sig_t.to_numpy().astype(np.int64), side="right") - 1
    tdays = set(np.asarray(dates)[jj])
    out["trades_whose_premise_day_flips"] = int(sum(1 for x in np.asarray(dates)[jj] if x in set(flip)))
    return out


# ---------------------------------------------------------------- 이력 필요량
def coverage():
    out = {}
    for sess in ("24h", "ext"):
        S, L = P.bars5("SOXS", sess), P.bars5("SOXL", sess)
        ms, ml = (S["t"] >= START_T) & (S["t"] < CUT), (L["t"] >= START_T) & (L["t"] < CUT)
        ts, ws = S["t"][ms], S["wall"][ms]
        o = {"soxs_5m_intrabars": int(ms.sum()), "soxl_5m_intrabars": int(ml.sum())}
        for size in (5, 40, 60):
            o[f"soxs_chart_bars_{size}m"] = int(len(np.unique(ts - (ws % size) * MIN)))
        o["soxs_trading_days"] = int(len(np.unique(E.base5("SOXS")["sd"][(E.base5("SOXS")["t"] >= START_T) & (E.base5("SOXS")["t"] < CUT)])))
        out[sess] = o
    return out


def chart_gap_exposure():
    S, L = P.bars5("SOXS", "24h"), P.bars5("SOXL", "24h")
    ml = (L["t"] >= START_T) & (L["t"] < CUT)
    out = {"soxl_bars_2026": int(ml.sum())}
    k = kst_vec(L["t"])
    for size in (5, 40, 60):
        key_s = set((S["t"] - (S["wall"] % size) * MIN).tolist())
        kl = L["t"] - (L["wall"] % size) * MIN
        miss = np.array([x not in key_s for x in kl.tolist()])
        out[f"soxl_bars_without_soxs_chart_bar_{size}m"] = int((miss & ml).sum())
        out[f"..._of_which_kst_hours_{size}m"] = int((miss & ml & k).sum())
    return out


def gap0400():
    out = {}
    for sym in ("SOXL", "SOXS"):
        b = E.base5(sym)
        f = np.flatnonzero(b["wall"] == 240)
        f = f[f > 0]
        f26 = f[(b["t"][f] >= START_T) & (b["t"][f] < CUT)]
        gap = (b["t"][f26] - b["t"][f26 - 1]) / MIN
        big = f26[gap > 480]
        out[sym] = {"bars_0400_2026": int(len(f26)), "gap_gt_480min": int(len(big)),
                    "dates_et": [str(pd.Timestamp(int(x), tz="UTC").tz_convert(ET).date()) for x in b["t"][big]]}
    return out


def main():
    E.set_era("live")
    E.set_cutoff(pd.Timestamp("2026-12-07 20:00", tz=ET))
    res = {"calendar": calendar_check(), "deadline": deadline_check()}

    base, sigs, open_pos = sim()
    port, _ = P.simulate("24h")
    same = (len(base) == len(port) and np.array_equal(base.entry_t.to_numpy(np.int64), port.entry_t.to_numpy(np.int64))
            and np.allclose(base.ret.to_numpy(), port.ret.to_numpy(), atol=0, rtol=0))
    b_cut = base[base.exit_t <= CUT]
    res["baseline"] = {"identical_to_r1_pine_port_simulate": bool(same), **summarize(b_cut),
                       "n_incl_open_and_after_cut": int(len(base)), "open_position_at_end": open_pos is not None}
    s26 = sigs[sigs.t_sig >= START_T]
    res["signal_alert_vs_entry"] = {
        "qualifying_signals_after_start": int(len(s26)),
        "outcomes": {k: int(v) for k, v in s26.outcome.value_counts().items()},
        "signals_while_in_position": int(s26.in_pos_at_sig.sum()),
    }
    res["exit_mix"] = {k: int(v) for k, v in b_cut.how.value_counts().items()}

    # Pine 하드코딩 달력으로 기한을 계산해도 같은가
    pl, _, _ = sim(deadline="pine_list")
    res["deadline_pine_list_vs_xcals_in_sim"] = diff_trades(base, pl)

    # 04:00 480분 규칙
    res["gap0400"] = gap0400()
    ng, _, _ = sim(gap_rule=False)
    res["gap_rule_off_vs_on_24h"] = {**diff_trades(base, ng), "variant": summarize(ng[ng.exit_t <= CUT])}

    # kstOnly=false: 기한 봉에서 재매수(실시간에선 step 2 가 done 을 기다려 놓침), 종가 5분 전 매수(기한 불일치)
    nk, nks, _ = sim(kst_only=False)
    nk_dl_engine, own = engine_deadline_vec(nk.entry_t.to_numpy(np.int64))
    nk_dl_pine = pine_deadline_vec(nk.entry_t.to_numpy(np.int64))
    res["kst_off"] = {**summarize(nk[nk.exit_t <= CUT]),
                      "entries_on_deadline_exit_bar(realtime_would_miss)": int(nk.entry_on_deadline_bar.sum()),
                      "entries_where_pine_deadline_ne_engine_C1": int(((nk_dl_engine != nk_dl_pine) & own).sum())}

    # 하위 봉 누락 가설
    res["chart_gap_exposure"] = chart_gap_exposure()
    drops = {}
    for mode in ("5m", "40m", "60m"):
        dv, _, _ = sim(drop=mode)
        drops[mode] = {**diff_trades(base, dv), "variant": summarize(dv[dv.exit_t <= CUT])}
    res["drop_hypothesis_trade_diffs"] = drops

    res["premise_sensitivity"] = premise_sensitivity(b_cut, sigs)

    # 신호 시각(ET) 구간 분포: 16:00~20:00 만 '오늘 종가'(d0)를 쓰고 나머지는 전날 종가(d1)를 쓴다
    loc = pd.DatetimeIndex(b_cut.sig_t.to_numpy(np.int64), tz="UTC").tz_convert(ET)
    wm = (loc.hour * 60 + loc.minute).to_numpy()
    res["entered_signal_et_window"] = {
        "00:00-04:00": int(((wm > 0) & (wm <= 240)).sum() + (wm == 0).sum()),
        "04:00-09:30": int(((wm > 240) & (wm <= 570)).sum()),
        "09:30-16:00": int(((wm > 570) & (wm <= 960)).sum()),
        "16:00-20:00": int(((wm > 960) & (wm <= 1200)).sum()),
        "20:00-24:00": int((wm > 1200).sum()),
    }

    # 일봉 time 이 전날 20:00(야간 세션 시작)으로 찍히면 closeOf(d0t) 가 하루 앞당겨져 그 세션 종가(미래)를 쓴다.
    # 그 경우를 흉내: 신호 시각 t 의 세션일(엔진 규칙 date(t+4h) 이상 첫 거래일) 종가 < EMA20 을 바로 쓴다.
    c = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXX"].dropna()
    dates = np.array(pd.Index(c.index).astype(str).str[:10])
    below = c.to_numpy(float) < E.ema(c.to_numpy(float), 20)
    pos = {d: k for k, d in enumerate(dates)}

    def premise_misstamped(t):
        loc_t = pd.Timestamp(int(t), tz="UTC").tz_convert(ET)
        key = (loc_t + pd.Timedelta(hours=4)).tz_localize(None).normalize()
        sd = int(np.searchsorted(X_DAYS, np.datetime64(key.date(), "D")))
        d = str(X_DAYS[sd])
        if d not in pos:        # 자료 끝 뒤(아직 없는 일봉)는 실시간처럼 마지막 일봉
            return bool(below[-1])
        return bool(below[pos[d]])

    lk, _, _ = sim(premise=premise_misstamped)
    lk = lk[lk.exit_t <= CUT]
    res["premise_if_daily_time_misstamped_lookahead"] = {**summarize(lk), **diff_trades(b_cut, lk)}
    res["coverage_from_startT"] = coverage()

    # 표가 '정상'으로 받는 연장(ext) 차트·경고만 뜨는 정규장 차트가 24시간 R1 거래를 얼마나 재현하나
    sess_cmp = {}
    for s in ("ext", "reg"):
        v, _, _ = sim(session=s)
        v = v[v.exit_t <= CUT]
        d = diff_trades(b_cut, v)
        sess_cmp[s] = {**summarize(v), "same_trades_as_24h": int(len(b_cut) - d["only_base"]), **d}
    res["session_vs_24h"] = sess_cmp

    # 같은 40분·60분 차트 봉 안에서 매수·매도가 끝나 배경색·선이 안 보이는 거래
    et = b_cut.entry_t.to_numpy(np.int64)
    xt = b_cut.exit_bar.to_numpy(np.int64)
    loc_e = pd.DatetimeIndex(et, tz="UTC").tz_convert(ET)
    loc_x = pd.DatetimeIndex(xt, tz="UTC").tz_convert(ET)
    we = (loc_e.hour * 60 + loc_e.minute).to_numpy().astype(np.int64)
    wx = (loc_x.hour * 60 + loc_x.minute).to_numpy().astype(np.int64)
    res["trades_inside_one_chart_bar"] = {f"{s}m": int(((et - (we % s) * MIN) == (xt - (wx % s) * MIN)).sum())
                                          for s in (40, 60)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
