"""soxs_low_rebound.pine(목표·손절·지켜보는 시간·큰 시점 필터 13개·프리장 저점 판)을 1분봉 위에서 쓰인 순서 그대로 돌려
연구 거래(code/vol_ablation.trades)와 맞춘다.

차트 = SIP 전체 봉(04:00~20:00 ET, 2026-12-06 20:00 ET부터 야간 SIP 포함) = TradingView 연장 시간 1분봉 차트.
봉마다 Pine 순서: 프리장 저가 → 1) 세션 끝 봉에서 경매가로 손절→목표→끝 청산, 다음 날 시가·애프터 끝 청산 → 장부 →
2) newDay(세션 번호+1, 오늘 시가, 달리는 저점(프리장 선택)) / 정규장 새 저점 → 3) 직전 봉 신호면 이번 봉 시가 진입 →
4) 지켜보는 봉(진입 봉 포함)에서 손절 먼저·목표, 시가와 min/max 체결(16:00 경매 봉은 isPost 아님 → 안 봄) → 5) 필터·신호.
Pine v6 규칙: na와의 비교(==, != 포함)는 모두 false다(Pine 공식 문서 Type system 'na value'). 그래서 'var int preKey = na'에서
'preKey != dkey'는 영원히 false이고 프리장 저가는 한 번도 저장되지 않는다(as_written). 고친 판(fixed: na(preKey) or …)도 같이 돌린다.
일봉 값 = request.security(정규장 일봉, [close[1], open[1], close[4], sma5[1], sma20[1]], lookahead_on)을 XNYS 세션별
첫 정규장 1분봉 시가·종가 시각에 시작하는 봉 시가(없으면 마지막 정규장 봉 종가)로 흉내 낸다. 차트 봉은 '시작 시각 ≤ 봉 시각'인
마지막 세션의 일봉에 붙인다(프리장 봉은 전 세션 일봉 → 표시만 하루 묵음, 신호는 정규장 봉에서만 나므로 영향 없음).
신호는 진입일 2026-07-01~12-09만 받는다(6/24부터 돌려 상태를 데움, 창 밖 신호는 fired만 세움). 창 없이 돌린 결과도 비교한다.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/pine_mirror2.py   → verify/pine_mirror2.json
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))
import hold as Hd  # noqa: E402

Hd.raw = lambda: pd.read_parquet(Hd.COMBINED)          # 캐시를 다시 쓰지 않고 읽기만
import vol as V  # noqa: E402
import vol_ablation as VA  # noqa: E402
import pine_mirror as PM  # noqa: E402  (SIP 봉 적재 sip() 재사용)

ET = Hd.ET
PINE = ROOT / "soxs_low_rebound.pine"
OUT = HERE / "pine_mirror2.json"
WIN = PM.WIN
NAN = math.nan
FILTER_MAP = {"없음": "none", "5일선 위": "sma5_up", "5일선 아래": "sma5_dn", "20일선 위": "sma20_up", "20일선 아래": "sma20_dn",
              "전일 상승": "prev_up", "전일 하락": "prev_dn", "최근 3일 상승": "r3_up", "최근 3일 하락": "r3_dn",
              "갭 상승": "gap_up", "갭 하락": "gap_dn", "급락 뒤(시가 −3%)": "dip", "급락 아님": "nodip"}
EXIT_MAP = {"그날 종가": "C0", "애프터 끝(20:00 ET)": "A0", "다음 날 시가": "O1", "다음 날 종가": "C1"}
WATCH_MAP = {"정규장만": "reg", "프리·애프터까지": "ext", "야간까지": "night"}
C1 = "다음 날 종가"
SETTINGS = [
    dict(tag="default", W=120, x=7.0, usePre=False, flt="20일선 위", tgt=2.0, stp=10.0, exitSel=C1, watch="정규장만"),
    dict(tag="W90_X6_prevdn_T3_ext", W=90, x=6.0, usePre=False, flt="전일 하락", tgt=3.0, stp=0.0, exitSel=C1, watch="프리·애프터까지"),
    dict(tag="W120_X4_base", W=120, x=4.0, usePre=False, flt="없음", tgt=0.0, stp=0.0, exitSel=C1, watch="정규장만"),
    dict(tag="W120_X4_r3dn", W=120, x=4.0, usePre=False, flt="최근 3일 하락", tgt=0.0, stp=0.0, exitSel=C1, watch="정규장만"),
    dict(tag="W120_X4_pre", W=120, x=4.0, usePre=True, flt="없음", tgt=0.0, stp=0.0, exitSel=C1, watch="정규장만"),
    dict(tag="W120_X4_T5_ext", W=120, x=4.0, usePre=False, flt="없음", tgt=5.0, stp=0.0, exitSel=C1, watch="프리·애프터까지"),
]


def ne(a, b):
    """Pine v6 '!=': 한쪽이 na면 false."""
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return False
    return a != b


def eq(a, b):
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return False
    return a == b


def isna(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def dstr(dkey):
    return f"{dkey // 10000}-{dkey // 100 % 100:02d}-{dkey % 100:02d}"


# ───────────────────────── 차트 봉·일봉 ─────────────────────────

def chart():
    d = PM.sip()
    et = d["start"].dt.tz_convert(ET)
    return dict(n=len(d), ns=d["start"].dt.as_unit("ns").astype("int64").to_numpy(),
                et=et.dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
                o=d["open"].to_numpy(float), h=d["high"].to_numpy(float), l=d["low"].to_numpy(float),
                c=d["close"].to_numpy(float), hh=et.dt.hour.to_numpy(), mm=et.dt.minute.to_numpy(),
                mon=et.dt.month.to_numpy(), dom=et.dt.day.to_numpy(), dow=et.dt.dayofweek.to_numpy(),
                dkey=(et.dt.year * 10000 + et.dt.month * 100 + et.dt.day).to_numpy())


def daily():
    """정규장 일봉 흉내: 세션별 시가(첫 정규장 봉 시가)·종가(종가 시각 봉 시가, 없으면 마지막 정규장 봉 종가)."""
    import exchange_calendars as xc
    s = xc.get_calendar("XNYS").schedule.loc["2025-01-01":Hd.EXAMPLE]
    raw = pd.read_parquet(Hd.COMBINED)
    sip = raw[raw["feed"] == "sip"].sort_values("start").drop_duplicates("start")
    ns = sip["start"].dt.as_unit("ns").astype("int64").to_numpy()
    o, c = sip["open"].to_numpy(float), sip["close"].to_numpy(float)
    opens = s["open"].dt.as_unit("ns").astype("int64").to_numpy()
    closes = s["close"].dt.as_unit("ns").astype("int64").to_numpy()
    n = len(s)
    op, cl = np.full(n, np.nan), np.full(n, np.nan)
    fallback = []
    for q in range(n):
        a, b = np.searchsorted(ns, [opens[q], closes[q]])
        if b <= a:
            continue
        op[q] = o[a]
        if b < len(ns) and ns[b] == closes[q]:
            cl[q] = o[b]
        else:
            cl[q] = c[b - 1]
            fallback.append(str(s.index[q].date()))
    vals = np.full((n, 5), np.nan)                     # dC1, dO1, dC4, dS5, dS20 (일봉 q에서 본 값)
    for q in range(n):
        if q >= 1:
            vals[q, 0], vals[q, 1] = cl[q - 1], op[q - 1]
        if q >= 4:
            vals[q, 2] = cl[q - 4]
        if q >= 5:
            vals[q, 3] = cl[q - 5:q].mean()
        if q >= 20:
            vals[q, 4] = cl[q - 20:q].mean()
    return dict(dates=np.array(s.index.strftime("%Y-%m-%d")), open_ns=opens, close_ns=closes, op=op, cl=cl,
                vals=vals, close_fallback=fallback)


# ───────────────────────── Pine 거울 ─────────────────────────

def f_ok(sel, dv, dayOpen, runLow):
    dC1, dO1, dC4, dS5, dS20 = dv                     # NaN 비교는 False (v6와 같음)
    return {"없음": True, "5일선 위": dC1 > dS5, "5일선 아래": dC1 < dS5, "20일선 위": dC1 > dS20,
            "20일선 아래": dC1 < dS20, "전일 상승": dC1 > dO1, "전일 하락": dC1 < dO1, "최근 3일 상승": dC1 > dC4,
            "최근 3일 하락": dC1 < dC4, "갭 상승": dayOpen > dC1, "갭 하락": dayOpen < dC1,
            "급락 뒤(시가 −3%)": runLow <= dayOpen * 0.97, "급락 아님": runLow > dayOpen * 0.97}.get(sel, True)


def simulate(B, DY, cfg, fix_prekey=False, gate=True, force=None):
    """force = {날짜: bool}: 그날 신호의 필터 결정을 바꿔 본다(공식 일봉 값이 문턱 근처에서 다를 때의 민감도)."""
    W, xPct, usePre, flt = cfg["W"], cfg["x"], cfg["usePre"], cfg["flt"]
    exitSel, tgtPct, stpPct, watchSel = cfg["exitSel"], cfg["tgt"], cfg["stp"], cfg["watch"]
    o, h, l, c, hh, mm, dk, et, ns = B["o"], B["h"], B["l"], B["c"], B["hh"], B["mm"], B["dkey"], B["et"], B["ns"]
    qmap = np.searchsorted(DY["open_ns"], ns, side="right") - 1
    sessIdx, runLow, lowMin, preLow, preKey, dayOpen = 0, NAN, None, NAN, None, NAN
    fired = enterNext = posOpen = False
    entryPx, entrySess, entryDate, ahLast = NAN, None, None, NAN
    st = dict(trades=0, wins=0, sumR=0.0, eq=1.0, peak=1.0, mdd=0.0)
    prev_in, prev_dk, prev_half = False, None, False
    trades, signals, cur = [], [], None
    sig_info = None
    for t in range(B["n"]):
        dkey = int(dk[t])
        mon, dom, dow = int(B["mon"][t]), int(B["dom"][t]), int(B["dow"][t])
        isHalf = (mon == 11 and dow == 4 and 23 <= dom <= 29) or (mon == 12 and dom == 24) or (mon == 7 and dom == 3)
        hm = int(hh[t]) * 60 + int(mm[t])
        inReg = (570 <= hm < 780) if isHalf else (570 <= hm < 960)
        minsOpen = hm - 570
        newDay = inReg and ((not prev_in) or ne(dkey, prev_dk))
        endedSess = prev_in and ((not inReg) or newDay)
        closeMin = 780 if prev_half else 960
        closePx = o[t] if ((not inReg) and hm == closeMin) else (c[t - 1] if t > 0 else NAN)
        todayEnd = 780 if isHalf else 960
        isPre = 240 <= hm < 570
        isPost = (not inReg) and todayEnd < hm < 1200
        isNight = hm >= 1200 or hm < 240
        watched = inReg or (watchSel != "정규장만" and (isPre or isPost)) or (watchSel == "야간까지" and isNight)
        q = int(qmap[t])
        dv = tuple(DY["vals"][q]) if q >= 0 else (NAN,) * 5
        tgtLv = entryPx * (1 + tgtPct / 100) if (tgtPct > 0 and posOpen) else NAN
        stpLv = entryPx * (1 - stpPct / 100) if (stpPct > 0 and posOpen) else NAN
        # 프리장 저가
        if isPre:
            new_key = (preKey is None or preKey != dkey) if fix_prekey else ne(preKey, dkey)
            if new_key:
                preKey, preLow = dkey, l[t]
            else:
                preLow = NAN if math.isnan(preLow) else min(preLow, l[t])
        # 1) 세션 끝·다음 날 시가·애프터 끝 청산
        exitPx, kind = NAN, None
        if posOpen and endedSess:
            if not math.isnan(stpLv) and closePx <= stpLv:
                exitPx, kind = closePx, "auction_stop"
            elif not math.isnan(tgtLv) and closePx >= tgtLv:
                exitPx, kind = closePx, "auction_target"
            elif (exitSel == "그날 종가" and sessIdx == entrySess) or (exitSel == C1 and sessIdx == entrySess + 1):
                exitPx, kind = closePx, "end_close"
        if posOpen and math.isnan(exitPx) and exitSel == "다음 날 시가" and newDay and sessIdx == entrySess:
            exitPx, kind = o[t], "next_open"
        if posOpen and math.isnan(exitPx) and exitSel == "애프터 끝(20:00 ET)":
            if ne(dkey, entryDate) or hh[t] >= 20:
                exitPx, kind = ahLast, "after_end"
            else:
                ahLast = c[t]
        if not math.isnan(exitPx):
            book(st, trades, cur, exitPx, entryPx, kind, et[t])
            cur, posOpen = None, False
        # 2) 새 정규장 세션·달리는 저점
        if newDay:
            sessIdx += 1
            dayOpen = o[t]
            if usePre and eq(preKey, dkey) and not math.isnan(preLow) and preLow <= l[t]:
                runLow, lowMin = preLow, -1
            else:
                runLow, lowMin = l[t], minsOpen
            fired = (t == 0) and minsOpen > 0
        elif inReg and not math.isnan(runLow) and l[t] < runLow:
            runLow, lowMin = l[t], minsOpen
        # 3) 직전 봉 신호 → 이번 봉 시가 진입
        if enterNext and inReg and not newDay:
            posOpen, entryPx, entrySess, entryDate, ahLast = True, o[t], sessIdx, dkey, c[t]
            cur = dict(date=dstr(dkey), entry_et=et[t][11:], entry_px=float(o[t]), **sig_info)
        enterNext = False
        # 4) 목표·손절(지켜보는 봉, 진입 봉 포함)
        tgtNow = entryPx * (1 + tgtPct / 100) if (tgtPct > 0 and posOpen) else NAN
        stpNow = entryPx * (1 - stpPct / 100) if (stpPct > 0 and posOpen) else NAN
        hitPx, kind = NAN, None
        if posOpen and watched:
            if not math.isnan(stpNow) and l[t] <= stpNow:
                hitPx, kind = min(o[t], stpNow), "hit_stop"
            elif not math.isnan(tgtNow) and h[t] >= tgtNow:
                hitPx, kind = max(o[t], tgtNow), "hit_target"
        if not math.isnan(hitPx):
            book(st, trades, cur, hitPx, entryPx, kind, et[t])
            cur, posOpen = None, False
        # 5) 필터·신호(봉 종가 확정)
        fOk = f_ok(flt, dv, dayOpen, runLow)
        if force and inReg and dstr(dkey) in force:
            fOk = force[dstr(dkey)]
        trig = runLow * (1 + xPct / 100)
        armed = inReg and not isHalf and not fired and not math.isnan(runLow) and lowMin is not None and lowMin <= W - 1
        sigRaw = armed and c[t] >= trig and minsOpen <= 388
        if sigRaw:
            fired = True
            info = dict(date=dstr(dkey), sig_et=et[t][11:], low=float(runLow), low_min=int(lowMin),
                        dC1=dv[0], dO1=dv[1], dC4=dv[2], dS5=dv[3], dS20=dv[4], day_open=float(dayOpen), f_ok=bool(fOk))
            if gate and not (WIN[0] <= dkey <= WIN[1]):
                info["status"] = "gated"
            elif not fOk:
                info["status"] = "skip_filter"
            elif posOpen:
                info["status"] = "skip_holding"
                info["holding_since"] = cur["date"] if cur else None
            else:
                info["status"] = "signal"
                enterNext = True
                sig_info = dict(sig_et=info["sig_et"], low=info["low"], low_min=info["low_min"])
            signals.append(info)
        prev_in, prev_dk, prev_half = inReg, dkey, isHalf
    open_pos = None
    if posOpen:
        open_pos = dict(cur, mark_px=float(c[-1]), mark_bar=et[-1], mark_r=float(c[-1] / entryPx - 1))
    table = dict(trades=st["trades"], win=st["wins"] / st["trades"] if st["trades"] else None,
                 mean=st["sumR"] / st["trades"] if st["trades"] else None, cum=st["eq"] - 1, mdd=st["mdd"])
    return dict(trades=trades, signals=signals, open=open_pos, table=table)


def book(st, trades, cur, px, entryPx, kind, bar_et):
    r = px / entryPx - 1
    st["trades"] += 1
    st["wins"] += 1 if r > 0 else 0
    st["sumR"] += r
    st["eq"] *= 1 + r
    st["peak"] = max(st["peak"], st["eq"])
    st["mdd"] = min(st["mdd"], st["eq"] / st["peak"] - 1)
    cur.update(exit_px=float(px), exit_kind=kind, exit_et=bar_et[5:], r=float(r))
    trades.append(cur)


# ───────────────────────── 연구 ─────────────────────────

def research(D, B, SE, PL, cfg):
    P = "pre" if cfg["usePre"] else "reg"
    X = cfg["x"] / 100
    E = EXIT_MAP[cfg["exitSel"]]
    T = cfg["tgt"] / 100 if cfg["tgt"] > 0 else None
    S = cfg["stp"] / 100 if cfg["stp"] > 0 else None
    M = WATCH_MAP[cfg["watch"]]
    F = FILTER_MAP[cfg["flt"]]
    name = VA.nm(P, cfg["W"], X, E, T, S, M, F)
    df = VA.trades(D, B, SE, PL, P, cfg["W"], X, E, T, S, M, F)
    trades = [dict(date=r.date, entry_et=r.entry_et, entry_px=float(r.p0), exit_px=float(r.p0 * (1 + r.R)),
                   exit_et=r.exit_et, r=float(r.R), tie=bool(r.tie)) for r in df.itertuples()]
    taken = {t["date"] for t in trades}
    events = {}
    for k, j, p0, low in V.detect(D, X, cfg["W"], P, PL):
        date = str(D["dates"][k].date())
        f = V.day_features(D, SE, k, low, p0)
        qq = int(np.searchsorted(SE["open"], int(D["open_ns"][k])))
        cl, op = SE["cl"], SE["op"]
        entry_t = int(D["open_ns"][k]) + j * V.MIN
        events[date] = dict(status="taken" if date in taken else ("filtered" if not f[F] else "holding"),
                            entry_et=pd.Timestamp(entry_t, tz="UTC").tz_convert(ET).strftime("%H:%M"), p0=float(p0),
                            low=float(low), pc=float(cl[qq - 1]), sma5=float(np.nanmean(cl[qq - 5:qq])),
                            sma20=float(np.nanmean(cl[qq - 20:qq])), prev_open=float(op[qq - 1]), c4=float(cl[qq - 4]),
                            o0=float(D["O"][k, 0]), f_pass=bool(f[F]))
    g = VA.row(name)
    return dict(name=name, trades=trades, events=events, grid=g, n=len(trades),
                cum=cum([t["r"] for t in trades]))


def cum(rs):
    return float(np.prod([1 + r for r in rs]) - 1) if rs else 0.0


def margin(flt, ev):
    """연구 사건의 필터 여유(비율). TradingView 공식 일봉 값·배당 조정으로 뒤집힐 수 있는 거리."""
    pc = ev["pc"]
    return {"20일선 위": pc / ev["sma20"] - 1, "20일선 아래": pc / ev["sma20"] - 1, "5일선 위": pc / ev["sma5"] - 1,
            "5일선 아래": pc / ev["sma5"] - 1, "전일 상승": pc / ev["prev_open"] - 1, "전일 하락": pc / ev["prev_open"] - 1,
            "최근 3일 상승": pc / ev["c4"] - 1, "최근 3일 하락": pc / ev["c4"] - 1,
            "갭 상승": ev["o0"] / pc - 1, "갭 하락": ev["o0"] / pc - 1}.get(flt)


# ───────────────────────── 비교 ─────────────────────────

def compare(R, Pn, cfg, D):
    rd = {t["date"]: t for t in R["trades"]}
    pdd = {t["date"]: t for t in Pn["trades"]}
    ps = {s["date"]: s for s in Pn["signals"]}
    half = {"2026-11-27"}
    rows = []
    for d in sorted(set(rd) & set(pdd)):
        a, b = rd[d], pdd[d]
        rows.append(dict(date=d, entry_et_r=a["entry_et"], entry_et_p=b["entry_et"], entry_diff=b["entry_px"] - a["entry_px"],
                         exit_et_r=a["exit_et"], exit_et_p=b["exit_et"], exit_px_r=a["exit_px"], exit_px_p=b["exit_px"],
                         exit_diff=b["exit_px"] - a["exit_px"], r_r=a["r"], r_p=b["r"], r_diff=b["r"] - a["r"],
                         kind_p=b["exit_kind"], tie_r=a["tie"]))
    reasons = []
    for d in sorted(set(rd) - set(pdd)):
        s = ps.get(d)
        if Pn["open"] and Pn["open"]["date"] == d:
            reasons.append(dict(date=d, side="research_only", code="pine_open_at_data_end"))
        elif s is None:
            reasons.append(dict(date=d, side="research_only", code="pine_no_signal",
                                why=f"연구 진입 {rd[d]['entry_et']} 저점 {R['events'][d]['low']:.4g}"))
        elif s["status"] == "skip_holding":
            pv = [t for t in Pn["trades"] if t["date"] < d][-1]
            why = f"Pine은 {s['sig_et']} 신호를 보유 중이라 건너뜀(Pine {pv['date']} 진입, 청산 {pv['exit_et']})"
            why += "; 그 진입은 연구에 없음" if pv["date"] not in rd else f"; 연구 청산 {rd[pv['date']]['exit_et']}"
            reasons.append(dict(date=d, side="research_only", code="pine_holding", why=why))
        elif s["status"] == "skip_filter":
            reasons.append(dict(date=d, side="research_only", code="pine_filter_blocked",
                                why=f"Pine dC1 {s['dC1']:.4g} dS20 {s['dS20']:.4g} dO1 {s['dO1']:.4g} dC4 {s['dC4']:.4g}"))
        else:
            reasons.append(dict(date=d, side="research_only", code=f"pine_{s['status']}"))
    for d in sorted(set(pdd) - set(rd)):
        ev = R["events"].get(d)
        if d in half:
            code = "half_day"
        elif d in D["dropped"]:
            code = "research_dropped_day"
        elif ev is None:
            code = "research_no_signal"
        else:
            code = f"research_{ev['status']}"
        why = None
        if ev and ev["status"] == "holding":
            pv = [t for t in R["trades"] if t["date"] < d][-1]
            why = f"연구는 {pv['date']} 자리(청산 {pv['exit_et']})를 들고 있어 건너뜀"
            why += "; 그 진입은 Pine에 없음" if pv["date"] not in pdd else f"; Pine 청산 {pdd[pv['date']]['exit_et']}"
        reasons.append(dict(date=d, side="pine_only", code=code, why=why, r_pine=pdd[d]["r"]))
    exit_mis = [r for r in rows if abs(r["exit_diff"]) >= 1e-9 or r["exit_et_r"] != r["exit_et_p"]]
    entry_mis = [r for r in rows if abs(r["entry_diff"]) >= 1e-9 or r["entry_et_r"] != r["entry_et_p"]]
    return dict(research_n=len(rd), pine_n=len(pdd), matched=len(rows),
                research_cum=cum([t["r"] for t in R["trades"]]), pine_cum=cum([t["r"] for t in Pn["trades"]]),
                same_entry=len(rows) - len(entry_mis), same_exit=len(rows) - len(exit_mis),
                max_abs_r_diff=max([abs(r["r_diff"]) for r in rows], default=0.0),
                entry_mismatch=entry_mis, exit_mismatch=exit_mis, unmatched=reasons)


# ───────────────────────── Pine 소스 정적 점검 ─────────────────────────

def static_checks():
    src = PINE.read_text(encoding="utf-8")
    lines = src.splitlines()
    out = {}
    for name in ("fltSel", "exitSel", "watchSel"):
        m = re.search(name + r'\s*=\s*input\.string\("([^"]*)".*?options=\[(.*?)\]', src)
        opts = re.findall(r'"([^"]*)"', m.group(2))
        lits = sorted(set(re.findall(name + r'\s*[!=]=\s*"([^"]*)"', src)))
        out[name] = dict(options=opts, compared=lits, unknown=[x for x in lits if x not in opts])
    cases = re.findall(r'^\s+"([^"]*)"\s*=>', src, re.M)
    out["switch"] = dict(cases=cases, options_missing=[x for x in out["fltSel"]["options"] if x not in cases])
    na_vars = re.findall(r"var\s+(?:int|float)\s+(\w+)\s*=\s*na", src)
    sites = []
    for i, ln in enumerate(lines, 1):
        code = ln.split("//")[0]
        for v in na_vars:
            if re.search(rf"\b{v}\s*(==|!=|<=|>=|<|>)|(==|!=|<=|>=|<|>)\s*{v}\b", code) and f"na({v})" not in code:
                sites.append(dict(line=i, var=v, code=code.strip()))
    out["na_compare_sites"] = sites
    return out


def subset(CH, keep):
    return {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in CH.items()} | dict(n=int(keep.sum()))


def rth_chart(CH, DY):
    """TradingView 정규장만 차트: XNYS 세션 [개장, 마감) 봉만(반일장 13:00 전까지)."""
    a = np.searchsorted(CH["ns"], DY["open_ns"]); b = np.searchsorted(CH["ns"], DY["close_ns"])
    keep = np.zeros(CH["n"], bool)
    for x, y in zip(a, b):
        keep[x:y] = True
    return subset(CH, keep)


def kinds(trades):
    out = {}
    for t in trades:
        out[t["exit_kind"]] = out.get(t["exit_kind"], 0) + 1
    return out


def short(cmp_):
    return dict(research_n=cmp_["research_n"], pine_n=cmp_["pine_n"], research_cum=cmp_["research_cum"],
                pine_cum=cmp_["pine_cum"], matched=cmp_["matched"], same_entry=cmp_["same_entry"],
                same_exit=cmp_["same_exit"], max_abs_r_diff=cmp_["max_abs_r_diff"],
                unmatched=[(u["date"], u["side"], u["code"]) for u in cmp_["unmatched"]],
                exit_mismatch=[(r["date"], r["exit_et_r"], r["exit_px_r"], r["exit_et_p"], r["exit_px_p"]) for r in cmp_["exit_mismatch"]])


def main():
    D = Hd.load()
    B, SE = V.bars(), V.sessions()
    V.session_prices(SE, B)
    PL = V.premarket_low(D, B)
    CH = chart()
    DY = daily()
    out = dict(meta=dict(data=str(Hd.COMBINED.relative_to(Hd.REPO)), chart="SIP 전체 봉(연장 시간, 12/6 20:00 ET부터 야간 SIP)",
                         warm_start=PM.WARM, window=list(WIN), bars=CH["n"], first_bar=CH["et"][0], last_bar=CH["et"][-1],
                         daily_close_fallback_sessions=DY["close_fallback"], dropped_days_in_window=[
                             x for x in D["dropped"] if "2026-07-01" <= x <= "2026-12-09"],
                         na_semantics="Pine v6: ==, != 등 모든 비교는 피연산자 하나라도 na면 false"),
               static=static_checks(), settings={})
    summary = []
    for cfg in SETTINGS:
        R = research(D, B, SE, PL, cfg)
        Pw = simulate(CH, DY, cfg)
        Pu = simulate(CH, DY, cfg, gate=False)
        cmp_w = compare(R, Pw, cfg, D)
        u_in = [t["date"] for t in Pu["trades"] if WIN[0] <= int(t["date"].replace("-", "")) <= WIN[1]]
        res = dict(config=cfg, research=dict(name=R["name"], n=R["n"], cum=R["cum"], grid=R["grid"], trades=R["trades"]),
                   pine=dict(n=len(Pw["trades"]), cum=cmp_w["pine_cum"], table=Pw["table"], trades=Pw["trades"],
                             open=Pw["open"], signals=Pw["signals"]),
                   compare=cmp_w,
                   ungated=dict(n=len(Pu["trades"]), dates_in_window_same=u_in == [t["date"] for t in Pw["trades"]],
                                table=Pu["table"], outside=[(t["date"], round(t["r"], 6)) for t in Pu["trades"]
                                                            if t["date"] not in {x["date"] for x in Pw["trades"]}],
                                open=(Pu["open"] or {}).get("date")))
        # 필터 결정 대조: 연구 사건 전부에서 Pine 흉내 일봉 값으로 본 결정과 연구 결정
        if cfg["flt"] != "없음":
            psig = {s["date"]: s for s in Pw["signals"]}
            agree = dis = 0
            near = []
            for d, ev in R["events"].items():
                s = psig.get(d)
                if s is not None:
                    if s["f_ok"] == ev["f_pass"]:
                        agree += 1
                    else:
                        dis += 1
                mg = margin(cfg["flt"], ev)
                if mg is not None and abs(mg) < 0.005:
                    near.append(dict(date=d, margin=mg, research_pass=ev["f_pass"], status=ev["status"]))
            flips = []
            for x in near:
                Pf_ = simulate(CH, DY, cfg, force={x["date"]: not x["research_pass"]})
                flips.append(dict(date=x["date"], forced_pass=not x["research_pass"], n=len(Pf_["trades"]),
                                  cum=cum([t["r"] for t in Pf_["trades"]]),
                                  changed=[t["date"] for t in Pf_["trades"]] != [t["date"] for t in Pw["trades"]]))
            res["filter_check"] = dict(agree=agree, disagree=dis, near_threshold_0p5pct=near, flip_test=flips)
        if cfg["usePre"]:
            Pf = simulate(CH, DY, cfg, fix_prekey=True)
            Pno = simulate(CH, DY, dict(cfg, usePre=False))
            res["pine_fixed_prekey"] = dict(n=len(Pf["trades"]), cum=cum([t["r"] for t in Pf["trades"]]),
                                            compare=compare(R, Pf, cfg, D), trades=Pf["trades"])
            res["as_written_equals_usePre_false"] = (
                [(t["date"], t["entry_et"], t["exit_px"]) for t in Pw["trades"]]
                == [(t["date"], t["entry_et"], t["exit_px"]) for t in Pno["trades"]])
        out["settings"][cfg["tag"]] = res
        line = dict(tag=cfg["tag"], research=R["name"], grid_n=(R["grid"] or {}).get("n"), grid_cum=(R["grid"] or {}).get("cum"),
                    research_n=R["n"], research_cum=R["cum"], pine_n=cmp_w["pine_n"], pine_cum=cmp_w["pine_cum"],
                    matched=cmp_w["matched"], same_entry=cmp_w["same_entry"], same_exit=cmp_w["same_exit"],
                    max_abs_r_diff=cmp_w["max_abs_r_diff"],
                    unmatched=[(u["date"], u["side"], u["code"]) for u in cmp_w["unmatched"]],
                    ungated_same=res["ungated"]["dates_in_window_same"], pine_open=(Pw["open"] or {}).get("date"),
                    pine_exit_kinds=kinds(Pw["trades"]), research_ties=sum(t["tie"] for t in R["trades"]))
        if cfg["usePre"]:
            fx = res["pine_fixed_prekey"]["compare"]
            line.update(fixed_n=fx["pine_n"], fixed_cum=fx["pine_cum"], fixed_matched=fx["matched"],
                        fixed_same_entry=fx["same_entry"], fixed_same_exit=fx["same_exit"],
                        fixed_unmatched=[(u["date"], u["side"], u["code"]) for u in fx["unmatched"]],
                        as_written_equals_usePre_false=res["as_written_equals_usePre_false"])
        if "filter_check" in res:
            line["filter_agree"] = res["filter_check"]["agree"]
            line["filter_disagree"] = res["filter_check"]["disagree"]
            line["filter_near"] = [(x["date"], round(x["margin"] * 100, 3), x["status"]) for x in res["filter_check"]["near_threshold_0p5pct"]]
            line["flip_test"] = [(x["date"], x["forced_pass"], x["n"], round(x["cum"], 6)) for x in res["filter_check"]["flip_test"]]
        summary.append(line)
    out["summary"] = summary
    # 덧붙임(요청 6설정 밖, 설명용): 정규장만 차트, 야간까지(12/6 전 TradingView SIP 차트에는 야간 봉 없음)
    CR = rth_chart(CH, DY)
    extra = {}
    for tag, cfg, chart_ in (("rth_default", SETTINGS[0], CR), ("rth_W120_X4_base", SETTINGS[2], CR),
                             ("ext_W120_X4_T5_night", dict(SETTINGS[5], tag="night", watch="야간까지"), CH)):
        R = research(D, B, SE, PL, cfg)
        Pn = simulate(chart_, DY, cfg)
        extra[tag] = dict(research=R["name"], bars=chart_["n"], pine_exit_kinds=kinds(Pn["trades"]),
                          **short(compare(R, Pn, cfg, D)))
    out["extra"] = extra
    sm = {s["tag"]: s for s in summary}
    pre = sm["W120_X4_pre"]
    out["explain"] = dict(
        exact=("default·W90_X6_prevdn_T3_ext·W120_X4_base·W120_X4_r3dn·W120_X4_T5_ext: 연구 거래와 날짜·진입 시각·진입가·청산 시각·"
               "청산가·수익·누적이 모두 같다(차이 0). 창 없이 돌려도 7/1~12/9 진입 거래는 같다(창 밖은 6월·12/10 진입만 더해짐)."),
        pre=(f"W120_X4_pre(usePre=true): 쓰인 그대로의 Pine은 {pre['pine_n']}번 {pre['pine_cum']*100:+.1f}%로 usePre=false와 거래가 완전히 같다"
             f"(as_written_equals_usePre_false={pre['as_written_equals_usePre_false']}). 연구는 {pre['research_n']}번 {pre['research_cum']*100:+.1f}%. "
             "원인: 79행 'if preKey != dkey'에서 preKey가 na라 v6 비교가 false → preKey·preLow가 영원히 na → 121행 'preKey == dkey'도 false. "
             f"어긋남 {len(pre['unmatched'])}날(연구에만 14: 신호 없음 5·보유 중 9, Pine에만 11: 연구 보유 중)과 같은 날 진입 시각 다름 "
             f"{pre['matched'] - pre['same_entry']}건은 모두 이 한 가지에서 나온 연쇄다. 'if na(preKey) or preKey != dkey'로 고친 판은 "
             f"{pre['fixed_n']}번 {pre['fixed_cum']*100:+.1f}%, 진입·청산 {pre['fixed_same_exit']}/{pre['fixed_n']} 일치, 어긋남 0."),
        filters=("필터 결정은 연구 사건 전부에서 같다(흉내 일봉 = 연구 정의). TradingView 일봉은 공식 시가·종가라 문턱 0.5% 안 사건은 "
                 "뒤집힐 수 있다: flip_test가 그때의 거래 수·누적."),
        extra=("rth_default는 28번 모두 정규장 봉 목표 체결이라 정규장만 차트에서도 같다. rth_W120_X4_base는 종가 경매 봉이 없어 49번 "
               "청산가 모두 15:59 봉 종가(다음 세션 09:30 봉에서 처리). 야간까지는 TradingView SIP 차트에 12/6 전 야간 봉이 없어 "
               "연구(Blue Ocean 야간 봉)와 7번 청산이 다르다."))
    out["pine_review"] = [
        dict(sev="high", what="usePre가 동작하지 않음(79행 preKey != dkey, preKey=na → v6 false)",
             fix="if na(preKey) or preKey != dkey"),
        dict(sev="low", what="정규장만 차트 경고(223행)가 종가 기반 끝(그날·다음 날 종가)·경매 목표/손절을 안 잡음 — 15:59 종가로 청산"),
        dict(sev="low", what="야간까지: 12/6 전 TradingView SIP 차트에 야간 봉이 없으면 연구(Blue Ocean)와 다름"),
        dict(sev="low", what="일봉 필터는 TradingView 공식 시가·종가(·배당 조정 설정)를 씀 — 문턱 근처 신호는 연구와 갈릴 수 있음"),
        dict(sev="cosmetic", what="프리장 봉에서는 정규장 일봉이 아직 오늘로 안 넘어가 '필터 지금' 칸이 하루 묵을 수 있음(신호는 정규장 봉이라 영향 없음)"),
        dict(sev="ok", what="switch(기본 가지 있음, 13개 문자열 모두 일치)·request.security 튜플·ticker.new(session.regular)·[1] 기록 참조·"
                           "줄 이음 들여쓰기·정의 전 사용 없음. plot.style_steplinebr는 soxl_lines.pine(v6)에서 이미 차트에 올려 쓰는 상수"),
    ]
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out["meta"], ensure_ascii=False, default=float))
    print(json.dumps(dict(static_unknown={k: v.get("unknown") for k, v in out["static"].items() if isinstance(v, dict)},
                          na_sites=out["static"]["na_compare_sites"]), ensure_ascii=False))
    for s in summary:
        print(json.dumps(s, ensure_ascii=False, default=float))
    for k, v in out["extra"].items():
        print(k, json.dumps(v, ensure_ascii=False, default=float)[:1500])


if __name__ == "__main__":
    main()
