"""V1 독립 재현(적대적) — SOXL·SOXS 롱숏 (2026-12-08, protocol.md).

longshort.py · short_leg.py · resilience_signals.py · 연속 음봉 엔진(engine.py 등)을 import 하지 않는다.
원자료(red_run_short_20261207/cache 의 5분봉 parquet, daily_yf.parquet, results/costs.json)만 읽어 다시 짠다.

독립으로 다시 짠 것
- 달력·세션일(ET+4시간 날짜 이상 첫 XNYS 거래일, 휴장일 체결 버림)·시간대(야간·프리·정규·애프터)·04:00 첫 봉 시가 보정
- 24시간 시간봉(20:00 ET 기준 size 분, 세션 경계에서 자름), 빨간 봉(co) 연속 수
- 숏 다리: R1(SOXL 40분 2번째 음봉 + SOXX 일봉 종가 < EMA20, SL5TP5|C1, kst), U3_C0_kst(3번째 음봉, C0, kst),
  J1(SOXX 30분 break 2번째 + EMA60 3봉 기울기 양→음 6봉 안, SL0TP8|C2, kst)
- 회복탄력성 원장(SOXX·QQQ × pre·full): 첫 하락·절반 회복·RS1(10세션 하락일 ≥3, 종가 ≥ 고점 과반)·
  RS2(하락일 ≥3, 절반 회복 과반, 직전 종가 > 5세션 전 종가)·회복력 약화 경고(RS2 세션, 하락 1시간 뒤 절반선 아래 2봉)
- 롱 다리: LC(절반 회복 뒤 첫 SOXL 봉)·LB(첫 하락 뒤 첫 SOXL 봉), 청산 K_END·Cn·SLxTPy|Cn·RL|Cn
- 진입(신호 뒤 첫 5분봉 시가 + 반 호가, 15분 안, 04:00 봉이면 04:05, kst 확인), 반 호가(costs.json, 월별, SOXL=SOXS 대리)
- 결합 F(선착순)·X(반대 신호 진입 봉 시가에 뒤집기), 창 안 순차
- 기준선: SOXL·SOXS 보유
- 미래정보 점검: 롱·숏 신호 각 100개를 신호 시각 뒤 자료를 지운 세계에서 다시 계산(롱은 5분 앞에서 자르면 안 나와야 함),
  RS 국면 100개(세션 시작에서 자름), 회복력 약화 경고 60개(그 시각에서 자름)
- 반박 점검: R1 전제 종가 출처(daily_yf vs SIP 15:55 봉)·같은 시각 종가 사용(엄격 변형), 손절·목표를 진입 봉부터 훑는 변형,
  캐시 겹침 값 일치, 거래 키 중복, 2025 보유 기준선

결과: ../results/verify_indep.json, ../results/verify_indep_trades_diff.csv
사용: py verify_indep.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RES = STUDY / "results"
RR = STUDY.parent / "red_run_short_20261207"
RAWC = RR / "cache"
COSTS_JSON = RR / "results" / "costs.json"
ET = "America/New_York"
MIN = 60_000_000_000
HOUR = 60 * MIN
DAY = 24 * HOUR
OV, PRE, REG, AFT = 0, 1, 2, 3
PH_NAMES = ("overnight", "pre", "regular", "after")


def ts(s):
    return pd.Timestamp(s, tz=ET).value


MAIN_CUT = ts("2026-12-07 20:00")
AUX_CUT = ts("2026-12-04 20:00")
SWITCH = ts("2026-12-06 21:00")           # 이 뒤 야간 체결은 SIP 에도 있다
LEDGER_START = "2024-11-04"
THR = {"SOXX": 0.01, "QQQ": 0.005}
EPS = 1e-10

# ---------------------------------------------------------------- 달력
_cal = xcals.get_calendar("XNYS", start="2024-06-01", end="2027-03-31")
_sch = _cal.schedule.loc["2024-06-01":"2027-03-30"]
DAYS = _sch.index.values.astype("datetime64[D]")
OPENS = pd.DatetimeIndex(_sch["open"]).as_unit("ns").asi8
CLOSES = pd.DatetimeIndex(_sch["close"]).as_unit("ns").asi8
SESS_END = np.array([ts(f"{d} 20:00") for d in DAYS.astype(str)], np.int64)
DSTR = DAYS.astype(str)


def sidx(d, side="left"):
    return int(np.searchsorted(DAYS, np.datetime64(pd.Timestamp(d).date(), "D"), side=side))


def session_key(t_ns):
    loc = pd.DatetimeIndex(np.asarray(t_ns, np.int64), tz="UTC").tz_convert(ET)
    key = (loc + pd.Timedelta(hours=4)).normalize().tz_localize(None).values.astype("datetime64[D]")
    return key, (loc.hour * 60 + loc.minute).to_numpy(np.int64)


def sd_of(t_ns):
    key, _ = session_key(t_ns)
    return np.searchsorted(DAYS, key).astype(np.int64)


def kst_open(t):
    hr = (np.asarray(t, np.int64) % DAY) // HOUR
    return (hr >= 23) | (hr < 15)


def next_kst_open(t):
    t = int(t)
    d0 = (t // DAY) * DAY
    hr = (t - d0) // HOUR
    return d0 + 23 * HOUR if 15 <= hr < 23 else t


# ---------------------------------------------------------------- 원자료
_RAWCACHE = {}


def raw(names, syms=("SOXL", "SOXS", "SOXX", "QQQ")):
    key = (tuple(names), tuple(syms))
    if key not in _RAWCACHE:
        parts = []
        for n in names:
            d = pd.read_parquet(RAWC / f"{n}.parquet")
            d = d[d.symbol.isin(syms)].copy()
            d["src"] = "boats" if n.startswith("boats") else "sip"
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        d["tn"] = pd.DatetimeIndex(d["start"]).as_unit("ns").asi8
        d = d.drop_duplicates(["symbol", "tn"], keep="last").sort_values(["symbol", "tn"]).reset_index(drop=True)
        _RAWCACHE[key] = {s: g.reset_index(drop=True) for s, g in d.groupby("symbol")}
    return _RAWCACHE[key]


WORLD_FILES = {"main": ["sip_5Min", "boats_5Min", "sip_5Min_live", "boats_5Min_live"],
               "aux": ["sip_5Min_2025a", "boats_5Min_2025a", "sip_5Min", "boats_5Min"]}
WORLD_CUT = {"main": MAIN_CUT, "aux": AUX_CUT}
WORLD_EVSTART = {"main": "2025-09-02", "aux": "2025-01-02"}

_COSTS = json.loads(COSTS_JSON.read_text(encoding="utf-8"))
HS_ALL = dict(_COSTS["half_spread"])
HS_MON = dict(_COSTS["monthly"])
HS_ALL["SOXL"] = HS_ALL["SOXS"]           # 대리값(롱 엔진과 같은 선택 — 그 선택 자체를 재현)
HS_MON["SOXL"] = HS_MON["SOXS"]


def bars5(world, sym, trunc=None):
    """5분봉 dict: t o h l c wall sd ph hs. trunc = 이 시각 이후 시작하는 봉 제거(미래정보 점검)."""
    d = raw(WORLD_FILES[world])[sym]
    tn = d["tn"].to_numpy()
    keep = tn < WORLD_CUT[world]
    if trunc is not None:
        keep &= tn + 5 * MIN <= trunc
    d = d[keep]
    tn = d["tn"].to_numpy()
    key, wall = session_key(tn)
    sd = np.searchsorted(DAYS, key).astype(np.int64)
    own = DAYS[np.clip(sd, 0, len(DAYS) - 1)] == key
    d, tn, wall, sd = d[own], tn[own], wall[own], sd[own]
    o, h, l, c = (d[k].to_numpy(float).copy() for k in ("open", "high", "low", "close"))
    ph = np.full(len(tn), OV, np.int8)
    ph[(wall >= 240) & (wall < 1200) & (tn < OPENS[sd])] = PRE
    ph[(tn >= OPENS[sd]) & (tn < CLOSES[sd])] = REG
    ph[(tn >= CLOSES[sd]) & (wall >= 240) & (wall < 1200)] = AFT
    f = np.flatnonzero(wall == 240)
    f = f[f > 0]
    o[f] = c[f - 1]
    h[f] = np.maximum(o[f], c[f])
    l[f] = np.minimum(o[f], c[f])
    out = dict(t=tn, o=o, h=h, l=l, c=c, wall=wall, sd=sd, ph=ph)
    if sym in HS_ALL:
        mon = DAYS[sd].astype("datetime64[M]").astype(str)
        hs = np.array([HS_ALL[sym][PH_NAMES[p]] for p in ph], float)
        for pi, pn in enumerate(PH_NAMES):
            for mm, v in HS_MON.get(sym, {}).get(pn, {}).items():
                hs[(ph == pi) & (mon == mm)] = v
        out["hs"] = hs
    return out


def tbars(b, size):
    """24시간 시간봉(20:00 ET 기준). 반환 dict: start end o h l c sd, sub(5분봉 → 시간봉 번호)."""
    m = (b["wall"] - 1200) % 1440
    binno = m // size
    key = b["sd"] * 100000 + binno
    st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    assert np.all(np.diff(key[st]) > 0)
    last = np.r_[st[1:] - 1, len(key) - 1]
    start = b["t"][st] - (m[st] - binno[st] * size) * MIN
    end = np.minimum(start + size * MIN, SESS_END[b["sd"][st]])
    sub = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(key)]))
    return dict(start=start, end=end, o=b["o"][st], h=np.maximum.reduceat(b["h"], st),
                l=np.minimum.reduceat(b["l"], st), c=b["c"][last], sd=b["sd"][st], sub=sub)


def runs(o, c):
    red = c < o
    out = np.zeros(len(red), np.int64)
    r = 0
    for i, x in enumerate(red):
        r = r + 1 if x else 0
        out[i] = r
    return out


def ema_rec(x, n):
    a = 2.0 / (n + 1)
    out = np.empty(len(x))
    e = np.nan
    for i, v in enumerate(x):
        e = v if i == 0 else a * v + (1 - a) * e
        out[i] = e
    return out


_DAILY = {}
# 반박용 스위치(기본값 = 연구 정의): R1 전제의 일봉 종가 출처('yf' = daily_yf.parquet, 'sip' = SIP 15:55 봉 종가로 바꿈),
# 손절·목표 훑기를 진입 봉부터 할지(엔진은 진입 다음 봉부터).
OPT = {"premise_src": "yf", "scan_from_entry": False, "premise_strict": False}   # strict: 종가 마감 시각 < 신호(같은 시각 제외)


def sip_daily_close(sym="SOXX"):
    """SIP 5분봉에서 세션별 정규장 마지막 봉(시작 = 마감 − 5분) 종가. {날짜 문자열: 종가}."""
    d = raw(["sip_5Min_2025a", "sip_5Min", "sip_5Min_live"], (sym,))[sym]
    tn = d["tn"].to_numpy()
    want = CLOSES - 5 * MIN
    j = np.searchsorted(tn, want)
    ok = (j < len(tn)) & (tn[np.clip(j, 0, len(tn) - 1)] == want)
    cl = d["close"].to_numpy(float)
    return {DSTR[i]: float(cl[j[i]]) for i in np.flatnonzero(ok)}


def soxx_daily():
    key = OPT["premise_src"]
    if key not in _DAILY:
        s = pd.read_parquet(RAWC / "daily_yf.parquet")["SOXX"].dropna()
        dates = pd.Index(s.index).astype(str)
        close_of = dict(zip(DSTR, CLOSES))
        known = np.array([close_of.get(d, ts(f"{d} 16:00")) for d in dates], np.int64)
        cl = s.to_numpy(float)
        if key == "sip":
            sp = sip_daily_close("SOXX")
            cl = np.array([sp.get(d, v) for d, v in zip(dates, cl)], float)
        _DAILY[key] = dict(dates=np.array(dates), close=cl, known=known)
    return _DAILY[key]


def r1_premise(t_sig, trunc=None):
    """SOXX 마지막 완성 일봉 종가 < 그날 EMA20(일봉 종가 재귀식). trunc 이면 그 뒤에 알려지는 일봉을 지우고 다시 계산."""
    d = soxx_daily()
    cl, kn = d["close"], d["known"]
    if trunc is not None:
        k = kn <= trunc
        cl, kn = cl[k], kn[k]
    e = ema_rec(cl, 20)
    j = np.searchsorted(kn, np.asarray(t_sig), side="left" if OPT["premise_strict"] else "right") - 1
    ok = j >= 1
    jj = np.clip(j, 0, len(cl) - 1)
    return ok & (cl[jj] < e[jj])


# ---------------------------------------------------------------- 숏 신호
def short_signals(world, rule, trunc=None):
    """(t_sig 배열, 정보 dict). 필터 통과 신호만(엔진 EVENT_START 이후 세션, t_sig < cutoff)."""
    cut = WORLD_CUT[world]
    evs = sidx(WORLD_EVSTART[world])
    if rule in ("R1", "U3_C0_kst"):
        b = bars5(world, "SOXL", trunc)
        T = tbars(b, 40)
        run = runs(T["o"], T["c"])
        k = 2 if rule == "R1" else 3
        i = np.flatnonzero(run == k)
        t_sig = T["end"][i]
        keep = (T["sd"][i] >= evs) & (t_sig < cut)
        i, t_sig = i[keep], t_sig[keep]
        if rule == "R1":
            m = r1_premise(t_sig, trunc)
            i, t_sig = i[m], t_sig[m]
        return t_sig, dict(i_bar=i, sd=T["sd"][i])
    if rule == "J1":
        b = bars5(world, "SOXX", trunc)
        T = tbars(b, 30)
        run = runs(T["o"], T["c"])
        prev_run = np.r_[0, run[:-1]]
        prev_low = np.r_[np.nan, T["l"][:-1]]
        sub = T["sub"]
        cand = (prev_run == 1)                    # k = prev_run + 1 = 2
        hit = cand[sub] & (b["c"] < prev_low[sub])
        hr = np.flatnonzero(hit)
        first = hr[np.r_[True, sub[hr][1:] != sub[hr][:-1]]] if len(hr) else hr
        i = sub[first]
        t_sig = b["t"][first] + 5 * MIN
        e60 = ema_rec(T["c"], 60)
        s3 = e60 - np.r_[np.full(3, np.nan), e60[:-3]]
        f = i - 1

        def at(a, idx):
            return np.where(idx >= 0, a[np.clip(idx, 0, len(a) - 1)], np.nan)
        now_neg = at(s3, f) < 0
        prev_pos = np.zeros(len(i), bool)
        for q in range(1, 7):
            prev_pos |= at(s3, f - q) > 0
        keep = (T["sd"][i] >= evs) & (t_sig < cut) & now_neg & prev_pos
        return t_sig[keep], dict(i_bar=i[keep], sd=T["sd"][i[keep]])
    raise ValueError(rule)


SHORT_EXIT = {"R1": "SL5TP5|C1", "U3_C0_kst": "C0", "J1": "SL0TP8|C2"}


# ---------------------------------------------------------------- 회복탄력성 원장
def ledger_sources(trunc=None):
    """{sym: (ov_t, ov_c, sip_t, sip_c)} — 야간 = BOATS(+ SWITCH 뒤 BOATS 없는 SIP 야간), 프리·정규 = SIP. start+5분 ≤ 12/7 20:00 ET."""
    names = ["sip_5Min_2025a", "boats_5Min_2025a", "sip_5Min", "boats_5Min", "sip_5Min_live", "boats_5Min_live"]
    out = {}
    lim = MAIN_CUT if trunc is None else min(MAIN_CUT, trunc)
    allr = raw(names, ("SOXX", "QQQ"))
    for sym in ("SOXX", "QQQ"):
        d = allr[sym]
        d = d[d.tn + 5 * MIN <= lim]
        _, wall = session_key(d.tn.to_numpy())
        night = (wall >= 1200) | (wall < 240)
        boats = d[d.src == "boats"]
        sip = d[d.src == "sip"]
        sipn = d[(d.src == "sip") & night & (d.tn >= SWITCH)]
        ov = pd.concat([boats, sipn]).sort_values("tn")
        out[sym] = (ov.tn.to_numpy(), ov.close.to_numpy(float), sip.tn.to_numpy(), sip.close.to_numpy(float),
                    ov.open.to_numpy(float), sip.open.to_numpy(float), lim)
    return out


def _slice(t, a, b):
    return np.searchsorted(t, a, "left"), np.searchsorted(t, b, "left")


def first_dip(ft, fc, fp, thr):
    peak = prev = pph = None
    for s, c, p in zip(ft, fc, fp):
        if p == REG:
            break
        if p != pph or s - prev > 15 * MIN:
            peak = c
        else:
            peak = max(peak, c)
            if c <= peak * (1 - thr) + 1e-10:
                return s + 5 * MIN, p, peak, c
        prev, pph = s, p
    return None


def recovery(ft, fc, dip_at, peak, low):
    prev_above = None
    k0 = np.searchsorted(ft, dip_at, "left")
    for s, c in zip(ft[k0:], fc[k0:]):
        end = s + 5 * MIN
        low = min(low, c)
        above = c >= (peak + low) / 2 - 1e-10
        if above and prev_above == s:
            return end
        prev_above = end if above else None
    return None


def loss_warning(ft, fc, dip_at, peak, low):
    prev_below = None
    k0 = np.searchsorted(ft, dip_at, "left")
    for s, c in zip(ft[k0:], fc[k0:]):
        end = s + 5 * MIN
        low = min(low, c)
        mid = (peak + low) / 2
        below = c < mid - EPS
        if end >= dip_at + 12 * 5 * MIN and below and prev_below == s:
            return end
        prev_below = end if below else None
    return None


def build_ledger(trunc=None, syms=("SOXX", "QQQ"), last_day="2026-12-07"):
    src = ledger_sources(trunc)
    rows = []
    d0, d1 = sidx(LEDGER_START), sidx(last_day, "right") - 1
    for sym in syms:
        ovt, ovc, st, sc, _, _, lim = src[sym]
        hist = {m: [] for m in ("full", "pre")}       # RS1: 완료 세션 결과(1/0/None) 최근 10
        past = {m: [] for m in ("full", "pre")}       # RS2: 원장 행 최근 10
        for di in range(d0, d1 + 1):
            day = DAYS[di]
            eve = (day - np.timedelta64(1, "D")).astype(str)
            w_ov = (ts(f"{eve} 20:00"), ts(f"{day} 04:00"))
            w_pre = (w_ov[1], int(OPENS[di]))
            w_reg = (int(OPENS[di]), int(CLOSES[di]))
            a, b = _slice(ovt, *w_ov)
            c0, c1 = _slice(st, *w_pre)
            e0, e1 = _slice(st, *w_reg)
            full_t = np.r_[ovt[a:b], st[c0:c1], st[e0:e1]]
            full_c = np.r_[ovc[a:b], sc[c0:c1], sc[e0:e1]]
            full_p = np.r_[np.full(b - a, OV), np.full(c1 - c0, PRE), np.full(e1 - e0, REG)]
            k = np.searchsorted(st[e0:e1], int(CLOSES[di]) - 5 * MIN)
            reg_close = sc[e0 + k] if (k < e1 - e0 and st[e0 + k] == int(CLOSES[di]) - 5 * MIN) else np.nan
            complete = int(CLOSES[di]) <= lim
            for mode in ("full", "pre"):
                if mode == "pre":
                    sel = full_p != OV
                    ft, fc, fp = full_t[sel], full_c[sel], full_p[sel]
                else:
                    ft, fc, fp = full_t, full_c, full_p
                avail = bool(np.any(fp == (OV if mode == "full" else PRE)))
                h = hist[mode]
                wins = sum(x == 1 for x in h)
                dips = sum(x in (0, 1) for x in h)
                rs1 = "waiting" if (len(h) < 10 or dips < 3) else ("strong" if 2 * wins > dips else "weak")
                P = past[mode][-10:]
                q = [r for r in P if r["available"] and not np.isnan(r["regular_close"]) and r["dip_at"] >= 0]
                half = sum(r["confirmed_at"] >= 0 for r in q)
                cl = [r["regular_close"] for r in P[-6:]]
                up = len(cl) == 6 and not any(np.isnan(cl)) and cl[-1] > cl[0] + EPS
                rs2 = bool(len(P) == 10 and len(q) >= 3 and 2 * half > len(q) and up)
                row = dict(date=str(day), sd=di, symbol=sym, mode=mode, available=avail, complete=complete,
                           rs1=rs1, rs2=rs2, regular_close=reg_close, dip_at=-1, confirmed_at=-1, warn_at=-1,
                           peak=np.nan, dip_close=np.nan)
                dip = first_dip(ft, fc, fp, THR[sym]) if avail else None
                outcome = None
                if dip is not None:
                    dip_at, _, peak, low = dip
                    row.update(dip_at=int(dip_at), peak=peak, dip_close=low)
                    conf = recovery(ft, fc, dip_at, peak, low)
                    row["confirmed_at"] = -1 if conf is None else int(conf)
                    if not np.isnan(reg_close):
                        outcome = int(reg_close >= peak - 1e-10)
                    if rs2:
                        wa = loss_warning(full_t, full_c, dip_at, peak, low)
                        row["warn_at"] = -1 if wa is None else int(wa)
                if complete:
                    h.append(outcome)
                    if len(h) > 10:
                        h.pop(0)
                past[mode].append(row)
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 진입·청산
class Exec:
    def __init__(self, world, sym, trunc=None):
        self.world, self.sym = world, sym
        self.b = bars5(world, sym, trunc)
        self.cut = WORLD_CUT[world]
        self.n = len(self.b["t"])

    def entry(self, t_sig, kst=True, delay=0):
        b, t = self.b, self.b["t"]
        ts_ = int(t_sig) + delay * MIN
        j = int(np.searchsorted(t, ts_, "left"))
        if j >= self.n:
            return None
        if b["wall"][j] == 240 and j + 1 < self.n:
            j += 1
        if t[j] - ts_ > 15 * MIN:
            return None
        if kst and not (kst_open(ts_) and kst_open(t[j])):
            return None
        return dict(ej=j, t_entry=int(t[j]), epx=b["o"][j] * (1 + b["hs"][j]), sd_entry=int(b["sd"][j]))

    def at_close(self, T, ej, hs_from_fin=False):
        b, t = self.b, self.b["t"]
        jc = int(np.searchsorted(t, T, "left")) - 1
        if not (jc >= ej and T <= self.cut and jc >= 0 and t[jc] >= T - 30 * MIN):
            return None
        if jc + 1 < self.n and t[jc + 1] == T:
            fj, px = jc + 1, b["o"][jc + 1]
        else:
            fj, px = jc, b["c"][jc]
        return dict(scan_end=jc, px=px, hs=b["hs"][fj] if hs_from_fin else b["hs"][jc], t_exit=int(T))

    def market(self, T, ej):
        b, t = self.b, self.b["t"]
        T = next_kst_open(T)
        if T > self.cut:
            return None
        jm = int(np.searchsorted(t, T, "left"))
        if not (jm < self.n and jm > ej):
            return None
        if not kst_open(t[jm]):
            jm = int(np.searchsorted(t, next_kst_open(t[jm]), "left"))
            if jm >= self.n:
                return None
        if b["wall"][jm] == 240 and jm + 1 < self.n:
            jm += 1
        return dict(scan_end=jm - 1, px=b["o"][jm], hs=b["hs"][jm], t_exit=int(t[jm]))

    def c_deadline(self, ej, n):
        b = self.b
        sd = b["sd"][ej]
        base = sd + int(b["t"][ej] >= CLOSES[sd] - 5 * MIN)
        return self.at_close(int(CLOSES[base + n]), ej)

    def k_end(self, ej):
        te = int(self.b["t"][ej])
        T = (te // DAY) * DAY + 15 * HOUR
        if T < te + HOUR:
            T += DAY
        r = self.at_close(T, ej, hs_from_fin=True)
        for _ in range(4):
            if r is not None or T + DAY > self.cut:
                break
            T += DAY
            r = self.at_close(T, ej, hs_from_fin=True)
        return r

    def run_exit(self, en, exit_name, warn_times=None, t_sig=None):
        """(ret, t_exit) 또는 None(청산 기한이 자료 끝 뒤 등). exit_name: C0..C4, K_END, SLxTPy|Cn, RL|Cn."""
        ej, epx = en["ej"], en["epx"]
        sl = tp = 0.0
        if exit_name == "K_END":
            dl = self.k_end(ej)
        elif exit_name.startswith("RL|"):
            cap = self.c_deadline(ej, int(exit_name[4:]))
            dl = cap
            ws = [w for w in (warn_times or []) if w > t_sig]
            if ws:
                mk = self.market(max(min(ws), en["t_entry"] + 1), ej)
                if mk is not None and (cap is None or mk["t_exit"] < cap["t_exit"]):
                    dl = mk
        elif exit_name.startswith("SL"):
            a, cap = exit_name.split("|")
            sl = int(a[2:a.index("TP")]) / 100
            tp = int(a[a.index("TP") + 2:]) / 100
            dl = self.c_deadline(ej, int(cap[1:]))
        elif exit_name.startswith("C"):
            dl = self.c_deadline(ej, int(exit_name[1:]))
        else:
            raise ValueError(exit_name)
        if dl is None:
            return None
        b = self.b
        stop = epx * (1 - sl) if sl > 0 else -1.0
        tgt = epx * (1 + tp) if tp > 0 else np.inf
        for j in range(ej + (0 if OPT["scan_from_entry"] else 1), dl["scan_end"] + 1):
            if stop > 0 and b["l"][j] <= stop:
                return min(b["o"][j], stop) * (1 - b["hs"][j]) / epx - 1, int(b["t"][j] + 5 * MIN)
            if tgt < np.inf and b["h"][j] >= tgt * (1 + max(0.0002, b["hs"][j])):
                return max(b["o"][j], tgt) / epx - 1, int(b["t"][j] + 5 * MIN)
        return dl["px"] * (1 - dl["hs"]) / epx - 1, dl["t_exit"]

    def flip_close(self, T):
        b, t = self.b, self.b["t"]
        j = int(np.searchsorted(t, T, "left"))
        if j < self.n and t[j] == T:
            return b["o"][j], b["hs"][j]
        return b["c"][j - 1], b["hs"][j - 1]


# ---------------------------------------------------------------- 후보 사건
def long_candidates(world, led, spec, exL):
    rs, sym, mode, kind, exit_name = spec["rs"], spec["sym"], spec["mode"], spec["kind"], spec["exit"]
    g = led[(led.symbol == sym) & (led["mode"] == mode)]
    on = (g.rs1 == "strong") if rs == "RS1" else g.rs2.astype(bool)
    warns = sorted(int(w) for w in g.warn_at if w >= 0)
    col = "confirmed_at" if kind == "LC" else "dip_at"
    out = []
    for r in g[on & (g[col] >= 0)].itertuples():
        t_sig = int(getattr(r, col))
        en = exL.entry(t_sig)
        if en is None:
            continue
        x = exL.run_exit(en, exit_name, warn_times=warns, t_sig=t_sig)
        if x is None or np.isnan(x[0]):
            continue
        out.append(dict(direction="long", symbol="SOXL", t_sig=t_sig, rs_sd=int(r.sd), ret=x[0], t_exit=x[1], **en))
    return out


def short_candidates(world, rule, exS, filt_on=None):
    t_sig, info = short_signals(world, rule)
    out = []
    for t, sdsig in zip(t_sig, sd_of(np.asarray(t_sig, np.int64) - 1)):
        if filt_on is not None and filt_on[sdsig]:
            continue
        en = exS.entry(int(t))
        if en is None:
            continue
        x = exS.run_exit(en, SHORT_EXIT[rule])
        if x is None or np.isnan(x[0]):
            continue
        out.append(dict(direction="short", symbol="SOXS", t_sig=int(t), ret=x[0], t_exit=x[1], **en))
    return out


def sequence(cands, lo, hi, policy, ex):
    c = [x for x in cands if lo <= x["sd_entry"] <= hi]
    c.sort(key=lambda x: (x["t_entry"], x["t_sig"], 0 if x["direction"] == "long" else 1))
    trades, cur = [], None
    for x in c:
        if cur is None or x["t_entry"] >= cur["t_exit"]:
            cur = dict(x, exit_how="own", ret_own=x["ret"], t_exit_own=x["t_exit"])
            trades.append(cur)
            continue
        if policy == "X" and x["direction"] != cur["direction"]:
            T = x["t_entry"]
            px, hs = ex[cur["symbol"]].flip_close(T)
            cur["ret"] = px * (1 - hs) / cur["epx"] - 1
            cur["t_exit"] = T
            cur["exit_how"] = "flip"
            cur = dict(x, exit_how="own", ret_own=x["ret"], t_exit_own=x["t_exit"])
            trades.append(cur)
    return trades


def comp(tr):
    r = np.array([t["ret"] for t in tr], float)
    return dict(n=int(len(r)), ret=float(np.prod(1 + r) - 1) if len(r) else 0.0)


MAIN_W = [("y2026", "2026-01-02", "2026-12-07"), ("A_sel", "2026-01-02", "2026-06-30"),
          ("A_conf", "2026-07-01", "2026-12-07"), ("B_sel", "2026-07-01", "2026-09-30"),
          ("B_conf", "2026-10-01", "2026-12-07"), ("recent_q", "2026-09-08", "2026-12-07")]
AUX_W = [("aux2025", "2025-01-02", "2025-12-31")]


def wb(a, b):
    return sidx(a, "left"), sidx(b, "right") - 1


def rs_on_arr(led, spec):
    g = led[(led.symbol == spec["sym"]) & (led["mode"] == spec["mode"])]
    on = (g.rs1 == "strong").to_numpy() if spec["rs"] == "RS1" else g.rs2.to_numpy(bool)
    arr = np.zeros(len(DAYS) + 1, bool)
    arr[g.sd.to_numpy()[on]] = True
    return arr


# ---------------------------------------------------------------- 비교
_MAXD = {"epx": 0.0, "ret": 0.0, "ret_own": 0.0}
ZL = {}


def compare_trades(mine, ref, label):
    """mine: 거래 dict 목록, ref: CSV 부분 DataFrame. 행 단위 비교."""
    ref = ref.sort_values(["t_entry", "t_sig"]).reset_index(drop=True)
    diffs = []
    rk = {(int(a), r): i for i, (a, r) in enumerate(zip(ref.t_entry, ref.direction))}
    mk = {(t["t_entry"], t["direction"]): t for t in mine}
    KEYDUP[label] = dict(ref_dup=len(ref) - len(rk), mine_dup=len(mine) - len(mk))   # 0 이어야 키 비교가 빠짐없다
    match = 0
    for key, t in mk.items():
        if key not in rk:
            diffs.append(dict(case=label, kind="only_mine", direction=key[1], entry_et=fmt(key[0]), t_sig=fmt(t["t_sig"]),
                              ret_mine=t["ret"]))
            continue
        r = ref.iloc[rk[key]]
        bad = []
        if int(r.t_sig) != t["t_sig"]:
            bad.append("t_sig")
        if int(r.t_exit) != t["t_exit"]:
            bad.append("t_exit")
        if r.exit_how != t["exit_how"]:
            bad.append("exit_how")
        _MAXD["epx"] = max(_MAXD["epx"], abs(float(r.epx) - t["epx"]))
        _MAXD["ret"] = max(_MAXD["ret"], abs(float(r.ret) - t["ret"]))
        _MAXD["ret_own"] = max(_MAXD["ret_own"], abs(float(r.ret_own_rule) - t["ret_own"]))
        if abs(float(r.epx) - t["epx"]) > 1e-6:          # CSV 는 소수 6자리
            bad.append("epx")
        if abs(float(r.ret) - t["ret"]) > 1.5e-6:
            bad.append("ret")
        if abs(float(r.ret_own_rule) - t["ret_own"]) > 1.5e-6:
            bad.append("ret_own")
        if int(r.t_exit_own_rule) != t["t_exit_own"]:
            bad.append("t_exit_own")
        if bad:
            diffs.append(dict(case=label, kind="field", fields="|".join(bad), direction=key[1], entry_et=fmt(key[0]),
                              exit_mine=fmt(t["t_exit"]), exit_ref=fmt(int(r.t_exit)), ret_mine=t["ret"],
                              ret_ref=float(r.ret), how_mine=t["exit_how"], how_ref=r.exit_how,
                              own_mine=t["ret_own"], own_ref=float(r.ret_own_rule)))
        else:
            match += 1
    for key in rk:
        if key not in mk:
            r = ref.iloc[rk[key]]
            diffs.append(dict(case=label, kind="only_ref", direction=key[1], entry_et=fmt(key[0]), t_sig=fmt(int(r.t_sig)),
                              ret_ref=float(r.ret)))
    return dict(mine=len(mine), ref=len(ref), matched=match, diffs=len(diffs)), diffs


def fmt(ns):
    return pd.Timestamp(int(ns), tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------- 실행
def main():
    t0 = time.time()
    out = {"notes": [], "checks": {}}
    cj = json.loads((RES / "candidates.json").read_text(encoding="utf-8"))
    C = {c["id"]: c for c in cj["candidates"]}
    ids = ["K03865", "K03869"] + cj["selection"]["A"]["picked"][:3] + cj["selection"]["B"]["picked"][:3]

    print("원장...", flush=True)
    led = build_ledger()
    print(f"  {len(led)}행 {time.time() - t0:.0f}s", flush=True)
    out["checks"]["ledger"] = ledger_checks(led)

    ex = {w: {"SOXL": Exec(w, "SOXL"), "SOXS": Exec(w, "SOXS")} for w in ("main", "aux")}
    short_cache = {}
    long_cache = {}
    all_diffs = []
    res = {}
    for cid in ids:
        c = C[cid]
        spec = c["spec"]
        r = {"label": c["label"], "why": c["why"], "windows": {}, "trades": {}}
        for world, wins in (("main", MAIN_W), ("aux", AUX_W)):
            cands = []
            if spec["long"]:
                key = (world, json.dumps(spec["long"], sort_keys=True))
                if key not in long_cache:
                    long_cache[key] = long_candidates(world, led, spec["long"], ex[world]["SOXL"])
                cands += long_cache[key]
            if spec["short"]:
                filt = rs_on_arr(led, spec["long"]) if (spec["filt"] == "S1" and spec["long"]) else None
                key = (world, spec["short"], spec["filt"], json.dumps(spec["long"], sort_keys=True) if filt is not None else "")
                if key not in short_cache:
                    short_cache[key] = short_candidates(world, spec["short"], ex[world]["SOXS"], filt)
                cands += short_cache[key]
            for wname, a, b in wins:
                lo, hi = wb(a, b)
                tr = sequence(cands, lo, hi, spec["policy"], ex[world])
                mine = comp(tr)
                refw = c["windows"].get(wname, {})
                ok = (mine["n"] == refw.get("n")) and abs(mine["ret"] - refw.get("ret", np.nan)) <= 2e-5 * max(1, abs(mine["ret"]))
                r["windows"][wname] = dict(mine=mine, ref=dict(n=refw.get("n"), ret=refw.get("ret")), match=bool(ok))
                if wname == "y2026":
                    ZL[cid] = dict(zero_length=zero_length(tr), flips=sum(1 for t in tr if t["exit_how"] == "flip"))
                if wname in ("y2026", "aux2025"):
                    ref = pd.read_csv(RES / f"trades_{cid}.csv")
                    ref = ref[ref.window == wname]
                    s, d = compare_trades(tr, ref, f"{cid}|{wname}")
                    r["trades"][wname] = s
                    all_diffs += d
        res[cid] = r
        print(cid, {w: (v["mine"]["n"], round(v["mine"]["ret"], 5), v["match"]) for w, v in r["windows"].items()},
              {w: (v["matched"], v["mine"], v["ref"]) for w, v in r["trades"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    out["combos"] = res
    out["notes"] = list(NOTES)
    out["checks"]["trade_key_duplicates"] = dict(KEYDUP)
    out["buy_hold"] = buy_hold(ex)
    out["buy_hold_aux2025"] = buy_hold_aux(ex)
    print("반박 점검(전제 출처·진입 봉·캐시)...", flush=True)
    out["checks"]["premise_source"] = premise_source_check(led, ex, C, ids)
    out["checks"]["entry_bar_scan"] = entry_bar_scan_check(led, ex, C, ids)
    out["checks"]["cache_overlap"] = cache_overlap_check()
    print(f"  {time.time() - t0:.0f}s", flush=True)
    out["sensitivity"] = sensitivity(led, ex, short_cache)
    out["zero_length_trades_y2026"] = ZL
    out["short_only"] = short_only(ex, short_cache)
    print("미래정보 점검...", flush=True)
    out["causality"] = {} if os.environ.get("VI_SKIP_CAUSALITY") else causality(led, ex)
    if not os.environ.get("VI_SKIP_CAUSALITY"):
        out["causality"].update(causality_extra(led))
    out["data_checks"] = data_checks(ex)
    pd.DataFrame(all_diffs).to_csv(RES / "verify_indep_trades_diff.csv", index=False, encoding="utf-8-sig")
    out["n_trade_diffs"] = len(all_diffs)
    out["max_abs_diff_matched_trades"] = dict(_MAXD)
    out["trade_diffs_head"] = all_diffs[:60]
    wins_all = [(c, w, v["match"]) for c, r in res.items() for w, v in r["windows"].items()]
    trs = [(c, w, v) for c, r in res.items() for w, v in r["trades"].items()]
    out["summary"] = dict(
        combos=list(res.keys()),
        windows_matched=f"{sum(m for _, _, m in wins_all)}/{len(wins_all)}",
        trades_matched=f"{sum(v['matched'] for _, _, v in trs)}/{sum(v['ref'] for _, _, v in trs)} "
                       f"(mine {sum(v['mine'] for _, _, v in trs)})",
        buy_hold_matched=f"{sum(v['match'] for s in out['buy_hold'].values() for v in s.values()) + sum(v['match'] for v in out['buy_hold_aux2025'].values())}"
                         f"/{sum(len(s) for s in out['buy_hold'].values()) + len(out['buy_hold_aux2025'])}",
        short_only_matched=f"{sum(1 for k, v in out['short_only'].items() if not k.startswith('_') and v.get('match'))}"
                           f"/{sum(1 for k in out['short_only'] if not k.startswith('_'))}")
    out["runtime_seconds"] = round(time.time() - t0)
    (RES / "verify_indep.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=_js), encoding="utf-8")
    print(f"끝 {time.time() - t0:.0f}s, 거래 차이 {len(all_diffs)}", flush=True)


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def tns(s):
    """시각 열 → ns 정수(UTC), 빈 값 −1."""
    s = pd.to_datetime(pd.Series(s), utc=True)
    v = s.dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype(np.int64)
    return np.where(s.isna().to_numpy(), -1, v)


def ledger_checks(led):
    """내 원장을 (a) 롱숏 연구 원장 resilience_days.parquet (b) 두 원 연구 sessions.csv 와 비교."""
    out = {}
    ref = pd.read_parquet(RES / "resilience_days.parquet")
    mine = led[(led.date >= "2025-01-02") & (led.date <= "2026-12-07")].copy()
    m = mine.merge(ref, on=["date", "symbol", "mode"], suffixes=("", "_r"), how="outer", indicator=True)
    out["vs_longshort_ledger_rows"] = dict(mine=len(mine), ref=len(ref), both=int((m._merge == "both").sum()))
    m = m[m._merge == "both"]

    res = {}
    for col in ("dip_at", "confirmed_at", "warn_at"):
        a = m[col].to_numpy(np.int64)
        b = tns(m[col + "_r"])
        bad = m[a != b]
        res[col] = dict(n=len(m), mismatch=len(bad),
                        examples=bad[["date", "symbol", "mode"]].head(5).to_dict("records"))
    res["available"] = dict(mismatch=int((m.available != m.available_r).sum()))
    res["rs1"] = dict(mismatch=int((m.rs1 != m.rs1_r).sum()),
                      examples=m.loc[m.rs1 != m.rs1_r, ["date", "symbol", "mode", "rs1", "rs1_r"]].head(5).to_dict("records"))
    res["rs2"] = dict(mismatch=int((m.rs2.astype(bool) != m.rs2_r.astype(bool)).sum()),
                      examples=m.loc[m.rs2.astype(bool) != m.rs2_r.astype(bool), ["date", "symbol", "mode"]].head(5).to_dict("records"))
    rc = np.where(np.isnan(m.regular_close.astype(float)) & np.isnan(m.regular_close_r.astype(float)), 0,
                  np.abs(m.regular_close.astype(float) - m.regular_close_r.astype(float)))
    res["regular_close"] = dict(mismatch=int(np.nansum(rc > 1e-6) + np.isnan(rc).sum()))
    out["vs_longshort_ledger"] = res
    # 원 연구 sessions.csv (2026-06-02 ~ 12-02): 원 연구는 6/2 에 빈 이력으로 시작 → 처음 10세션 RS 는 예열 차이
    pr = pd.read_csv(STUDY.parent / "premarket_recovery_20261204" / "sessions.csv")
    pr = pr[pr.symbol.isin(["SOXX", "QQQ"])]
    rl = pd.read_csv(STUDY.parent / "recovery_loss_20261204" / "sessions.csv")
    rl = rl[rl.symbol.isin(["SOXX", "QQQ"])]
    x = led.merge(pr, on=["date", "symbol", "mode"], suffixes=("", "_p")).merge(
        rl[["date", "symbol", "mode", "context", "warn_at"]], on=["date", "symbol", "mode"], suffixes=("", "_l"))
    dates = sorted(x.date.unique())
    after = x[x.date >= dates[10]]
    o2 = {}
    for col, colr in (("dip_at", "dip_at_p"), ("confirmed_at", "confirmed_at_p"), ("warn_at", "warn_at_l")):
        a = x[col].to_numpy(np.int64)
        b = tns(x[colr])
        if col == "warn_at":
            sel = (x.date >= dates[10]).to_numpy()
            a, b = a[sel], b[sel]
        o2[col] = dict(n=len(a), mismatch=int((a != b).sum()))
    o2["rs1_after_warmup"] = dict(n=len(after), mismatch=int((after.rs1 != after.regime).sum()),
                                  examples=after.loc[after.rs1 != after.regime, ["date", "symbol", "mode", "rs1", "regime"]].head(8).to_dict("records"))
    o2["rs2_after_warmup"] = dict(n=len(after), mismatch=int((after.rs2.astype(bool) != after.context.astype(bool)).sum()),
                                  examples=after.loc[after.rs2.astype(bool) != after.context.astype(bool), ["date", "symbol", "mode"]].head(8).to_dict("records"))
    o2["rs1_all_incl_warmup"] = dict(n=len(x), mismatch=int((x.rs1 != x.regime).sum()))
    o2["first_date"], o2["warmup_until"] = dates[0], dates[10]
    out["vs_original_sessions_csv"] = o2
    return out


def buy_hold(ex):
    ref = json.loads((RES / "baselines.json").read_text(encoding="utf-8"))["buy_hold_main"]
    out = {}
    for sym in ("SOXL", "SOXS"):
        b = ex["main"][sym].b
        out[sym] = {}
        for w, a, z in MAIN_W:
            lo, hi = wb(a, z)
            k = np.flatnonzero((b["sd"] >= lo) & (b["sd"] <= hi))
            r = b["c"][k[-1]] / b["o"][k[0]] - 1
            rr = ref[sym][w]["ret"]
            out[sym][w] = dict(mine=float(r), ref=rr, match=bool(abs(r - rr) < 1e-9), from_et=fmt(b["t"][k[0]]),
                               to_bar_et=fmt(b["t"][k[-1]]))
    return out


def short_only(ex, short_cache):
    """숏만(R1·U3·J1, S0) 창 성과 — short_summary.json seq_window_local 과 비교."""
    ss = json.loads((RES / "short_summary.json").read_text(encoding="utf-8"))
    out = {}
    for rule in ("R1", "U3_C0_kst", "J1"):
        for world, wins in (("main", MAIN_W), ("aux", AUX_W)):
            key = (world, rule, "S0", "")
            if key not in short_cache:
                short_cache[key] = short_candidates(world, rule, ex[world]["SOXS"])
            for w, a, z in wins:
                lo, hi = wb(a, z)
                m = comp(sequence(short_cache[key], lo, hi, "F", ex[world]))
                out[f"{rule}|{w}"] = dict(mine=m, n_candidates=len(short_cache[key]))
    out["_ref_keys_hint"] = list(ss.keys())[:10]
    # 참조: candidates.json checks.i_short_only_repro_b2 의 b2 값
    cj = json.loads((RES / "candidates.json").read_text(encoding="utf-8"))["checks"]["i_short_only_repro_b2"]
    wmap = {"y2026": "y2026", "A_sel": "A_sel", "A_conf": "A_conf", "B_sel": "B_sel", "B_conf": "B_conf",
            "recent_q": "recent_q", "aux2025": "aux2025"}
    for k, v in list(out.items()):
        if k.startswith("_"):
            continue
        if k in cj:
            n_ref, r_ref = cj[k]["b2"]
            v["ref_b2"] = [n_ref, r_ref]
            v["match"] = bool(v["mine"]["n"] == n_ref and abs(v["mine"]["ret"] - r_ref) < 6e-5 * max(1, abs(r_ref)))
    return out


def causality(led, ex, n_each=100, seed=20261208):
    rng = np.random.default_rng(seed)
    out = {}
    # 롱: LC·LB × RS1·RS2 × SOXX·QQQ × pre·full 의 2026 신호(RS 켜진 세션, 체결 가능) 풀에서 100개
    pool = []
    y0, y1 = wb("2026-01-02", "2026-12-07")
    for sym in ("SOXX", "QQQ"):
        for mode in ("full", "pre"):
            g = led[(led.symbol == sym) & (led["mode"] == mode) & (led.sd >= y0) & (led.sd <= y1)]
            for rs in ("RS1", "RS2"):
                on = (g.rs1 == "strong") if rs == "RS1" else g.rs2.astype(bool)
                for kind, col in (("LC", "confirmed_at"), ("LB", "dip_at")):
                    for r in g[on & (g[col] >= 0)].itertuples():
                        pool.append((sym, mode, rs, kind, int(r.sd), int(getattr(r, col)), r.date))
    pick = rng.choice(len(pool), size=min(n_each, len(pool)), replace=False)
    lres = []
    for p in pick:
        sym, mode, rs, kind, sd, t_sig, date = pool[p]
        col = "confirmed_at" if kind == "LC" else "dip_at"
        L = build_ledger(trunc=t_sig, syms=(sym,), last_day=date)
        row = L[(L["mode"] == mode) & (L.sd == sd)].iloc[0]
        rs_ok = (row.rs1 == "strong") if rs == "RS1" else bool(row.rs2)
        same = rs_ok and int(row[col]) == t_sig
        L2 = build_ledger(trunc=t_sig - 5 * MIN, syms=(sym,), last_day=date)
        row2 = L2[(L2["mode"] == mode) & (L2.sd == sd)].iloc[0]
        early = 0 <= int(row2[col]) <= t_sig - 5 * MIN
        early_same = int(row2[col]) == t_sig
        lres.append(dict(sym=sym, mode=mode, rs=rs, kind=kind, t_sig=fmt(t_sig), same_at_cut=bool(same),
                         fires_before=bool(early or early_same)))
    out["long"] = dict(n=len(lres), pool=len(pool), same=int(sum(x["same_at_cut"] for x in lres)),
                       fired_with_5min_less_data=int(sum(x["fires_before"] for x in lres)),
                       failures=[x for x in lres if not x["same_at_cut"] or x["fires_before"]][:10])
    # 숏: R1·U3·J1 의 2026 신호(필터 통과) 풀에서 100개. 신호 시각에서 자른 세계에서 같은 신호가 같은 시각에 나와야 한다.
    spool = []
    for rule in ("R1", "U3_C0_kst", "J1"):
        t_sig, info = short_signals("main", rule)
        sdv = sd_of(np.asarray(t_sig, np.int64) - 1)
        for t, s in zip(t_sig, sdv):
            if y0 <= s <= y1:
                spool.append((rule, int(t)))
    pick = rng.choice(len(spool), size=min(n_each, len(spool)), replace=False)
    sres = []
    for p in pick:
        rule, t = spool[p]
        tt, _ = short_signals("main", rule, trunc=t)
        tt = tt[tt <= t]
        same = bool(len(tt) and int(tt[-1]) == t)
        sres.append(dict(rule=rule, t_sig=fmt(t), same_at_cut=same, last_sig_in_cut_world=fmt(tt[-1]) if len(tt) else None))
    out["short"] = dict(n=len(sres), pool=len(spool), same=int(sum(x["same_at_cut"] for x in sres)),
                        by_rule={r: int(sum(1 for x in sres if x["rule"] == r)) for r in ("R1", "U3_C0_kst", "J1")},
                        failures=[x for x in sres if not x["same_at_cut"]][:10])
    return out


def long_candidates_kend_research(led, spec, exL):
    """protocol §6 사용자 본안 롱 청산을 '회복 연구의 한국 23:55 청산' 그대로 읽은 변형(민감도):
    세션일 D 의 한국 23:55 에 시작하는 SOXL 5분봉 시가에 판다(반 호가 차감). 회복 연구 simulate_fill 처럼 신호가
    [청산 − 15시간55분, 청산 − 10분] 밖이면 거래 없음, 그 봉이 없으면 거래 없음. 진입은 엔진 규칙 그대로."""
    g = led[(led.symbol == spec["sym"]) & (led["mode"] == spec["mode"])]
    on = (g.rs1 == "strong") if spec["rs"] == "RS1" else g.rs2.astype(bool)
    col = "confirmed_at" if spec["kind"] == "LC" else "dip_at"
    b = exL.b
    out, skipped = [], {"outside_window": 0, "no_exit_bar": 0, "no_entry": 0}
    for r in g[on & (g[col] >= 0)].itertuples():
        t_sig = int(getattr(r, col))
        xa = pd.Timestamp(f"{r.date} 23:55", tz="Asia/Seoul").value
        if not (xa - (15 * HOUR + 55 * MIN) <= t_sig <= xa - 10 * MIN):
            skipped["outside_window"] += 1
            continue
        en = exL.entry(t_sig)
        if en is None:
            skipped["no_entry"] += 1
            continue
        j = int(np.searchsorted(b["t"], xa, "left"))
        if not (j < exL.n and b["t"][j] == xa and xa <= exL.cut and j > en["ej"]):
            skipped["no_exit_bar"] += 1
            continue
        ret = b["o"][j] * (1 - b["hs"][j]) / en["epx"] - 1
        out.append(dict(direction="long", symbol="SOXL", t_sig=t_sig, rs_sd=int(r.sd), ret=ret, t_exit=int(xa), **en))
    return out, skipped


def sensitivity(led, ex, short_cache):
    out = {}
    base_long = dict(kind="LC", rs="RS1", sym="SOXX", mode="full", exit="K_END")
    eng = long_candidates("main", led, base_long, ex["main"]["SOXL"])
    rolled = [c for c in eng if c["t_exit"] - c["t_entry"] > 20 * HOUR]
    out["user_long_engine_kend"] = dict(candidates=len(eng), y2026=comp(sequence(eng, *wb("2026-01-02", "2026-12-07"), "F", ex["main"])),
                                        rolled_to_next_day=len(rolled),
                                        rolled_examples=[(fmt(c["t_entry"]), fmt(c["t_exit"]), round(c["ret"], 4)) for c in rolled[:5]])
    alt, skipped = long_candidates_kend_research(led, base_long, ex["main"]["SOXL"])
    out["user_long_research_2355"] = dict(candidates=len(alt), skipped=skipped,
                                          y2026=comp(sequence(alt, *wb("2026-01-02", "2026-12-07"), "F", ex["main"])))
    for rule, cid in (("R1", "K03865"), ("U3_C0_kst", "K03869")):
        sc = short_cache[("main", rule, "S0", "")]
        row = {}
        for w, a, z in MAIN_W:
            lo, hi = wb(a, z)
            e = comp(sequence(eng + sc, lo, hi, "X", ex["main"]))
            r = comp(sequence(alt + sc, lo, hi, "X", ex["main"]))
            so = comp(sequence(sc, lo, hi, "F", ex["main"]))
            row[w] = dict(engine_kend=e, research_2355=r, short_only=so,
                          g3_like_beats_short_only_engine=bool(e["ret"] > so["ret"]),
                          g3_like_beats_short_only_research=bool(r["ret"] > so["ret"]))
        out[f"{cid}_kend_variant"] = row
    return out


def zero_length(trs):
    return sum(1 for t in trs if t["t_exit"] == t["t_entry"])


def data_checks(ex):
    out = {}
    # 일봉 SOXX(daily_yf) 끝 날짜와 R1 전제의 오래된 값 위험: 12/7 정규장 뒤(16:00~20:00 ET) R1 후보 신호
    d = soxx_daily()
    out["daily_yf_last_date"] = str(d["dates"][-1])
    b = bars5("main", "SOXL")
    T = tbars(b, 40)
    run = runs(T["o"], T["c"])
    i = np.flatnonzero(run == 2)
    late = [fmt(t) for t in T["end"][i] if ts("2026-12-07 16:00") < t <= MAIN_CUT]
    out["soxl_k2_signals_after_dec7_close"] = late
    if late:
        sx = bars5("main", "SOXX")
        k = np.flatnonzero(sx["t"] == int(CLOSES[sidx("2026-12-07")]) - 5 * MIN)
        c127 = float(sx["c"][k[0]]) if len(k) else None
        cl = np.r_[d["close"], c127] if c127 else d["close"]
        e = ema_rec(cl, 20)
        out["dec7_soxx_close_from_sip"] = c127
        out["premise_with_dec7_close"] = bool(cl[-1] < e[-1])
        out["premise_with_stale_dec4"] = bool(d["close"][-1] < ema_rec(d["close"], 20)[-1])
    # 5분봉 큰 점프(분할 의심): 실행 종목 2026
    for sym in ("SOXL", "SOXS"):
        bb = ex["main"][sym].b
        r = bb["o"][1:] / bb["c"][:-1] - 1
        k = np.argsort(np.abs(r))[-3:]
        out[f"{sym}_largest_open_vs_prev_close"] = [(fmt(bb["t"][j + 1]), round(float(r[j]), 4)) for j in k]
    return out


KEYDUP = {}


def combo_cands(spec, led, ex, world):
    """캐시 없이 한 조합의 후보 사건 전부(OPT 스위치 반영)."""
    cands = []
    if spec["long"]:
        cands += long_candidates(world, led, spec["long"], ex[world]["SOXL"])
    if spec["short"]:
        filt = rs_on_arr(led, spec["long"]) if (spec["filt"] == "S1" and spec["long"]) else None
        cands += short_candidates(world, spec["short"], ex[world]["SOXS"], filt)
    return cands


def premise_source_check(led, ex, C, ids):
    """R1 전제(SOXX 일봉 종가 < EMA20)의 종가 출처 반박: daily_yf(배당 조정 가능) 대신 SIP 정규장 마지막 5분봉 종가."""
    out = {}
    d = pd.read_parquet(RAWC / "daily_yf.parquet")["SOXX"].dropna()
    sp = sip_daily_close("SOXX")
    rows = [(str(k), float(v), sp[str(k)]) for k, v in d.items() if str(k) in sp]
    rel = np.array([y / s - 1 for _, y, s in rows])
    big = [(k, round(y, 4), round(s, 4)) for (k, y, s), r in zip(rows, rel) if abs(r) > 0.001]
    out["yf_vs_sip_close"] = dict(n_days=len(rows), max_abs_rel=float(np.max(np.abs(rel))), median_rel=float(np.median(rel)),
                                  n_over_0p1pct=len(big), examples=big[:8],
                                  first_day=rows[0][0], last_day=rows[-1][0])
    # 변형: base(연구 정의), sip_close(SIP 15:55 봉 종가), strict_time(마감 시각 == 신호 시각이면 그 종가를 아직 모른다고 봄)
    VAR = {"base": dict(premise_src="yf", premise_strict=False), "sip_close": dict(premise_src="sip", premise_strict=False),
           "strict_time": dict(premise_src="yf", premise_strict=True)}
    default = dict(premise_src="yf", premise_strict=False)
    y0 = ts("2026-01-01 20:00")
    sig = {}
    for v, o in VAR.items():
        OPT.update(o)
        sig[v] = set(int(x) for x in short_signals("main", "R1")[0] if int(x) >= y0)
    OPT.update(default)
    close_ns = set(int(x) for x in CLOSES)
    out["r1_signals_2026"] = {v: dict(n=len(sig[v]), only_base=[fmt(t) for t in sorted(sig["base"] - sig[v])][:12],
                                      only_variant=[fmt(t) for t in sorted(sig[v] - sig["base"])][:12],
                                      n_only_base=len(sig["base"] - sig[v]), n_only_variant=len(sig[v] - sig["base"]))
                              for v in VAR}
    out["r1_signals_2026_at_exact_close_time"] = int(sum(t in close_ns for t in sig["base"]))
    res = {}
    for cid in ids:
        spec = C[cid]["spec"]
        if spec["short"] != "R1":
            continue
        row = {}
        for v, o in VAR.items():
            OPT.update(o)
            cands = combo_cands(spec, led, ex, "main")
            row[v] = {w: comp(sequence(cands, *wb(a, z), spec["policy"], ex["main"])) for w, a, z in MAIN_W}
        OPT.update(default)
        res[cid] = row
    row = {}
    for v, o in VAR.items():
        OPT.update(o)
        so = short_candidates("main", "R1", ex["main"]["SOXS"])
        row[v] = {w: comp(sequence(so, *wb(a, z), "F", ex["main"])) for w, a, z in MAIN_W}
    OPT.update(default)
    res["R1_short_only"] = row
    out["combos"] = res
    return out


def entry_bar_scan_check(led, ex, C, ids):
    """엔진은 손절·목표를 진입 다음 봉부터 훑는다. 진입 봉(시가 체결 뒤 같은 봉 안)부터 훑으면 어떻게 바뀌나."""
    out = {}
    for cid in ids:
        spec = C[cid]["spec"]
        uses_sltp = (spec["short"] in ("R1", "J1")) or (spec["long"] and spec["long"]["exit"].startswith("SL"))
        if not uses_sltp:
            continue
        row = {}
        for flag in (False, True):
            OPT["scan_from_entry"] = flag
            cands = combo_cands(spec, led, ex, "main")
            tr = sequence(cands, *wb("2026-01-02", "2026-12-07"), spec["policy"], ex["main"])
            row["from_entry" if flag else "engine"] = dict(
                y2026=comp(tr), recent_q=comp(sequence(cands, *wb("2026-09-08", "2026-12-07"), spec["policy"], ex["main"])),
                A_conf=comp(sequence(cands, *wb("2026-07-01", "2026-12-07"), spec["policy"], ex["main"])),
                B_conf=comp(sequence(cands, *wb("2026-10-01", "2026-12-07"), spec["policy"], ex["main"])),
                cand_rets={(c["direction"], c["t_entry"]): c["ret"] for c in cands})
        OPT["scan_from_entry"] = False
        a, b = row["engine"].pop("cand_rets"), row["from_entry"].pop("cand_rets")
        row["candidates_changed"] = int(sum(1 for k in a if k in b and abs(a[k] - b[k]) > 1e-12))
        row["candidates"] = len(a)
        out[cid] = row
    return out


def causality_extra(led, n_rs=100, n_warn=60, seed=20261209):
    """(a) RS1·RS2 국면 표시를 세션 시작(전 거래일 20:00 ET)에서 자른 자료로 다시 계산 — LH·S1·LC/LB 의 국면 조건.
    (b) 회복력 약화 경고 warn_at 을 그 시각에서 자른 자료로 다시 계산 — RL 청산."""
    rng = np.random.default_rng(seed)
    out = {}
    y0, y1 = wb("2026-01-02", "2026-12-07")
    g = led[(led.sd >= y0) & (led.sd <= y1)]
    pick = rng.choice(len(g), size=min(n_rs, len(g)), replace=False)
    rs_res = []
    for p in pick:
        r = g.iloc[p]
        cut = int(SESS_END[int(r.sd) - 1])
        L = build_ledger(trunc=cut, syms=(r.symbol,), last_day=r.date)
        q = L[(L["mode"] == r["mode"]) & (L.sd == r.sd)].iloc[0]
        rs_res.append(dict(date=r.date, symbol=r.symbol, mode=r["mode"], rs1=r.rs1, rs1_cut=q.rs1,
                           rs2=bool(r.rs2), rs2_cut=bool(q.rs2), same=bool(q.rs1 == r.rs1 and bool(q.rs2) == bool(r.rs2))))
    out["rs_at_session_start"] = dict(n=len(rs_res), same=int(sum(x["same"] for x in rs_res)),
                                      n_rs1_strong=int(sum(x["rs1"] == "strong" for x in rs_res)),
                                      n_rs2_on=int(sum(x["rs2"] for x in rs_res)),
                                      failures=[x for x in rs_res if not x["same"]][:10])
    w = g[g.warn_at >= 0]
    pick = rng.choice(len(w), size=min(n_warn, len(w)), replace=False)
    wr = []
    for p in pick:
        r = w.iloc[p]
        t = int(r.warn_at)
        L = build_ledger(trunc=t, syms=(r.symbol,), last_day=r.date)
        q = L[(L["mode"] == r["mode"]) & (L.sd == r.sd)].iloc[0]
        L2 = build_ledger(trunc=t - 5 * MIN, syms=(r.symbol,), last_day=r.date)
        q2 = L2[(L2["mode"] == r["mode"]) & (L2.sd == r.sd)].iloc[0]
        wr.append(dict(date=r.date, symbol=r.symbol, mode=r["mode"], warn=fmt(t), same=bool(int(q.warn_at) == t),
                       fires_earlier=bool(0 <= int(q2.warn_at) <= t - 5 * MIN or int(q2.warn_at) == t)))
    out["warn_at_cut"] = dict(n=len(wr), pool=len(w), same=int(sum(x["same"] for x in wr)),
                              fired_with_5min_less_data=int(sum(x["fires_earlier"] for x in wr)),
                              failures=[x for x in wr if not x["same"] or x["fires_earlier"]][:10])
    return out


def buy_hold_aux(ex):
    ref = json.loads((RES / "baselines.json").read_text(encoding="utf-8"))["buy_hold_aux2025"]
    out = {}
    for sym in ("SOXL", "SOXS"):
        b = ex["aux"][sym].b
        lo, hi = wb("2025-01-02", "2025-12-31")
        k = np.flatnonzero((b["sd"] >= lo) & (b["sd"] <= hi))
        r = b["c"][k[-1]] / b["o"][k[0]] - 1
        out[sym] = dict(mine=float(r), ref=ref[sym]["ret"], match=bool(abs(r - ref[sym]["ret"]) < 1e-9),
                        from_et=fmt(b["t"][k[0]]), to_bar_et=fmt(b["t"][k[-1]]))
    return out


def cache_overlap_check():
    """같은 (종목, 시작) 봉이 두 캐시에 있으면 값이 같은가 — raw() 의 keep='last' 선택이 결과를 바꾸지 않는지."""
    syms = ("SOXL", "SOXS", "SOXX", "QQQ")
    out = {}
    pairs = [("sip_5Min", "sip_5Min_live"), ("boats_5Min", "boats_5Min_live"), ("sip_5Min_live", "boats_5Min_live"),
             ("sip_5Min", "boats_5Min"), ("sip_5Min_2025a", "sip_5Min"), ("boats_5Min_2025a", "boats_5Min")]
    for a, b in pairs:
        A = pd.read_parquet(RAWC / f"{a}.parquet")
        B = pd.read_parquet(RAWC / f"{b}.parquet")
        A, B = A[A.symbol.isin(syms)], B[B.symbol.isin(syms)]
        m = A.merge(B, on=["symbol", "start"], suffixes=("_a", "_b"))
        cols = ["open", "high", "low", "close"]
        diff = ~np.isclose(m[[c + "_a" for c in cols]].to_numpy(float), m[[c + "_b" for c in cols]].to_numpy(float),
                           rtol=0, atol=1e-9)
        out[f"{a}|{b}"] = dict(overlap=len(m), differ=int(diff.any(axis=1).sum()))
    bl = pd.read_parquet(RAWC / "boats_5Min_live.parquet")
    bl = bl[bl.symbol.isin(syms) & (pd.DatetimeIndex(bl.start).as_unit("ns").asi8 >= SWITCH)]
    out["boats_live_bars_after_switch"] = dict(n=len(bl), first=str(bl.start.min()) if len(bl) else None,
                                               last=str(bl.start.max()) if len(bl) else None,
                                               all_after_main_cut=bool(len(bl) == 0 or
                                                                       pd.DatetimeIndex(bl.start).as_unit("ns").asi8.min() >= MAIN_CUT))
    return out


NOTES = [
    "독립성: longshort.py·short_leg.py·resilience_signals.py·red_run 엔진을 import 하지 않는다. 입력은 red_run_short_20261207/cache 의 "
    "5분봉 parquet·daily_yf.parquet 와 results/costs.json 뿐. 참조 파일(trades_*.csv·candidates.json·baselines.json·"
    "resilience_days.parquet·두 회복 연구 sessions.csv·short_summary.json)은 비교에만 쓴다.",
    "엔진 관례를 그대로 다시 짰다(프로토콜 §1 '엔진 그대로'): 신호 시각 = 봉 끝, 진입 = 신호 시각 이상 첫 5분봉 시가 + 반 호가(15분 안, "
    "04:00 봉이면 04:05 봉), kst = 신호·진입 모두 UTC 23~15시, 04:00 봉 시가를 직전 종가로 바꾸고 고저를 시가·종가로 줄임, "
    "손절·목표는 진입 다음 봉부터 훑기(진입 봉부터 훑는 변형을 checks.entry_bar_scan 에 따로 잼), 목표 체결 문턱 = 목표 × (1 + max(2bp, 반 호가)), "
    "Cn 기한 = 마감 시각 시작 봉 시가(없으면 직전 봉 종가).",
    "SOXL 반 호가: costs.json 에 SOXL 이 없어 SOXS 값(시간대·월별)을 대리로 썼다 — longshort 와 같은 선택을 재현한 것이고 독립 근거는 아니다.",
    "K_END: 프로토콜 §6 문구는 '회복 연구의 한국 23:55 청산'인데 longshort 는 엔진 K_END(한국 24:00 = UTC 15:00 시작 봉 시가)를 썼다. "
    "재현은 엔진 K_END 로 하고, 문구 그대로(23:55 봉 시가, 회복 연구 simulate_fill 의 신호 창 [청산−15시간55분, 청산−10분])는 "
    "sensitivity 에 따로 쟀다. 회복 연구의 진입(신호 + 5분 봉 시가)은 프로토콜 §1 이 엔진 진입을 정하므로 쓰지 않았다.",
    "R1 전제: bear25 R1 filt='reg.ema20.close' = atoms_regime.regime_masks — 신호 시각에 이미 알려진(마감 시각 ≤ 신호) 마지막 SOXX 일봉 "
    "종가 < 그 날 EMA20(daily_yf.parquet 전체 이력 재귀 EMA, 첫 값 = 첫 종가), 그리고 그 전날 값도 있어야 함(j ≥ 1). "
    "daily_yf 출처 반박은 checks.premise_source 에 있다.",
    "창 성과: 창 안 순차(창 첫날 빈손, 진입 세션이 창 안인 사건만, 창 끝을 넘는 거래는 자기 청산까지). 청산 기한이 자료 끝 뒤인 사건은 버림. "
    "X 에서는 이 때문에 자료 끝 근처의 반대 신호가 뒤집기를 일으키지 않는다(문자 그대로의 X 와 다른 끝 처리, 12/7 근처만 영향).",
    "윈도우 일치 허용 오차: 거래 수 같고 누적 수익 차이 ≤ 2e-5 × max(1,|수익|)(candidates.json 창 값이 float32). 거래 단위는 "
    "진입·청산 시각·청산 방식이 정확히 같고 epx ≤ 1e-6, ret ≤ 1.5e-6(CSV 소수 6자리).",
    "미래정보 점검: 롱 100·숏 100(2026 신호에서 무작위) + RS 국면 100(세션 시작에서 자름) + warn_at 60(그 시각에서 자름). "
    "롱·경고는 5분 앞에서 자르면 같은 신호가 나오지 않아야 한다(나오면 미래정보).",
]


if __name__ == "__main__":
    main()
