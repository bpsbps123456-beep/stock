"""지표 D '추세선'(structure_map/structure_map.pine) 11월 이후 점검 (2026-12-09, BRIEF.md 사전 등록).

엔진: Pine `engine()`을 계산 시간봉(정규장 60분봉, data.bars(sym, 60, 'reg'))에서 그대로 옮겼다.
  출발점은 structure_map/code/structure_ref.py(BTC 봉용). 지금 Pine과 다른 곳은 Pine을 따랐다(아래 DIFFS).
화면에 보이는 선: Pine은 실시간에 '끝나지 않은 계산 봉에서는 지난 봉 결과'를 보여 준다(lg). 그래서 봉 k 동안 보이는 선
  = 봉 k-1 마감까지 처리한 상태의 확립 선을 봉 k로 늘인 값(live). 봉 k 마감 뒤 상태(close)는 서버 대조용으로 따로 적는다.
1순위 지표(BRIEF §2 D):
  ① 닿음: live 확립 선에 닿은 봉(지지 저가 ≤ 선, 저항 고가 ≥ 선). 같은 선의 다음 닿음은 직전 봉이 선 밖(지지 저가 > 선,
     저항 고가 < 선)이었다가 다시 닿을 때(첫 닿음에도 같은 조건을 쓴다 — 위약 선과 같은 규칙으로 '선 쪽에서 다가와 닿음').
     수익 = 닿은 봉 종가 → 6·12봉 뒤 종가, 지지 +1·저항 −1 부호. 선을 지킨 비율 = 닿은 봉~6봉 뒤 종가 중 선 너머(지지 아래,
     저항 위) 마감이 없음. 위약 = 같은 선을 기준점 B 시점 ATR14의 ±1·±2배 평행 이동, 같은 닿음 규칙. 부트스트랩 2,000번.
  ② 돌파 확정(사건 6·7) 봉 종가 → 6·12봉 뒤 종가, 돌파 방향 부호. 대조 = 같은 종목 같은 창 안 아무 봉, 같은 방향, 2,000번.
비용 본값 0%. 편도 0.1%·0.25%는 민감도(왕복 2배를 뺀 값)로만.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

OUT = os.path.abspath(D.OUT)
RNG = np.random.default_rng(20261209)
NDRAW = 2000

# ── Pine 입력 기본값 ─────────────────────────────────────
PIV, MIN_GAP, MAX_LOOK, MAX_SLOPE = 5, 10, 300, 0.5
PROV, STALE_K = 20, 5.0
TOL_BK, TOL_TK, K_F, K_T = 0.3, 0.0, 3, 12
CALC_D = 180
SHIFTS = (-2, -1, 1, 2)
HS = (6, 12)
EV_NAME = {1: "마감 돌파", 2: "안착", 3: "Fake out", 4: "Trap", 5: "Fake out(꼬리)",
           6: "돌파 확정", 7: "돌파 확정(Fake out 무효)", 8: "리테스트"}

DIFFS = [
    "structure_ref.py에는 계산 기간(calcD 180일, conf) 문이 없다 → Pine처럼 conf 시작 전에는 기준점·선·판정을 하지 않는다(ATR·피벗·고저종 배열은 계속 쌓음).",
    "structure_ref.py ATR은 첫 봉 TR로 시작하는 RMA → Pine ta.atr(14)처럼 첫 14개 TR 단순평균으로 씨를 둔 RMA(자료가 2025-12-10부터라 11월 값엔 영향 없음).",
    "structure_ref.py에는 채널 반대선 판정기(ws)·4포인트가 있다 → 지금 Pine엔 없어서 뺐다(선 상태에는 영향 없음).",
    "structure_ref.py의 '활성 선이 broken' 분기는 Pine에서 생기지 않는다(돌파 확정 선은 바로 flp로 옮김) → 뺐다. 결과 같음.",
    "Pine 그리기는 request.security(lookahead_on)라 지난 봉(역사 구간)에서는 계산 봉 k의 마감 상태가 봉 k 시작부터 그려진다(한 계산 봉 미리 보기). 실시간에는 lg로 지난 봉 결과를 쓴다 → 평가는 실시간 기준(live = 봉 k-1 상태).",
]


# ── 돌파 판정기 (Pine type Watch / method step) ──────────
class Watch:
    __slots__ = ("s", "ep", "cnt", "ext", "prior", "last_ev", "rt_done")

    def __init__(self, s):
        self.s, self.ep, self.cnt, self.ext, self.prior, self.last_ev, self.rt_done = s, 0, 0, math.nan, math.nan, 0, False

    def step(self, o_, h_, l_, c_, lv, tb, tt):
        s = self.s
        y = s * lv
        ex = h_ if s > 0 else -l_
        c, o = s * c_, s * o_
        bc = c > y
        br = ex > y + tb
        ev = 0
        if self.ep == 0:
            if bc:
                self.ep, self.cnt, self.ext = 2, 1, ex
                ev = 7 if (not math.isnan(self.prior) and ex > self.prior) else 1
            elif br:
                self.ep, self.ext = 1, ex
            elif self.last_ev > 0 and not self.rt_done and ex >= y - tt:
                ev, self.rt_done = 8, True
        elif self.ep == 1:
            if ex > self.ext:
                self.ext = ex
            if bc:
                self.ep, self.cnt = 2, 1
                ev = 7 if (not math.isnan(self.prior) and self.ext > self.prior) else 1
            elif not br:
                ev = 5
                self.prior = self.ext if math.isnan(self.prior) else max(self.prior, self.ext)
                self.last_ev, self.rt_done, self.ep = 1, False, 0
        elif self.ep == 2:
            if ex > self.ext:
                self.ext = ex
            if bc:
                self.cnt += 1
                if self.cnt == 2 and o > y:
                    ev = 2
                if not math.isnan(self.prior) and self.ext > self.prior:
                    ev = 7
                elif self.cnt > K_T:
                    ev = 6
            else:
                ev = 3 if self.cnt <= K_F else 4
                self.prior = self.ext if math.isnan(self.prior) else max(self.prior, self.ext)
                self.last_ev, self.rt_done = 1, False
                self.ep = 3 if br else 0
        else:
            if bc:
                self.ep, self.cnt, self.ext = 2, 1, ex
                ev = 7 if ex > self.prior else 1
            elif br:
                if ex > self.ext:
                    self.ext = ex
                self.prior = max(self.prior, ex)
            else:
                self.ep = 0
        if ev in (6, 7):
            self.s = -self.s
            self.ep, self.cnt, self.prior, self.last_ev, self.rt_done = 0, 0, math.nan, 2, False
        return ev


class TL:
    __slots__ = ("id", "d", "ia", "ya", "ib", "yb", "w", "wm", "est", "broken", "atr_b", "t_est")

    def __init__(self, id_, d, ia, ya, ib, yb, w, atr_b):
        self.id, self.d, self.ia, self.ya, self.ib, self.yb, self.w = id_, d, ia, ya, ib, yb, w
        self.wm = Watch(1 if d < 0 else -1)
        self.est, self.broken, self.atr_b, self.t_est = False, False, atr_b, None

    def val(self, i):
        return self.ya + (self.yb - self.ya) * (i - self.ia) / (self.ib - self.ia)


EARLY_CLOSE = ("2025-12-24", "2026-11-27")   # NYSE 13:00 조기 폐장(오후 거래량이 오전의 2~12%로 확인)


def reg_bars(sym, mins=60):
    """정규장 N분봉. data.bars(sym, mins, 'reg')와 같은 정렬이되, 조기 폐장일 13:00 이후 1분봉(장 마감 뒤 거래)을 뺀다.
    data.bars는 시각만으로 정규장을 잘라 11/27 13:30·14:30·15:30 봉을 만든다 — 트레이딩뷰엔 없는 봉이라 선 값(봉 번호 비례)이 어긋난다."""
    d = D.minutes(sym)
    m = np.asarray(d.index.hour * 60 + d.index.minute)
    day = d.index.tz_localize(None).normalize()
    early = np.asarray(day.isin(pd.to_datetime(list(EARLY_CLOSE))))
    keep = (m >= 570) & (m < 960) & ~(early & (m >= 780))
    d, m, day = d[keep], m[keep], day[keep]
    slot = (m - 570) // mins
    g = d.groupby([day, slot])
    b = g.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Volume=("Volume", "sum")).reset_index()
    b.columns = ["day", "slot", "Open", "High", "Low", "Close", "Volume"]
    b["t"] = pd.DatetimeIndex([dd + pd.Timedelta(minutes=int(570 + s_ * mins)) for dd, s_ in zip(b["day"], b["slot"])]).tz_localize(D.ET)
    return b.set_index("t").drop(columns=["slot"])


def pine_atr(H, L, C, n=14):
    tr = np.empty(len(H))
    tr[0] = H[0] - L[0]
    tr[1:] = np.maximum.reduce([H[1:] - L[1:], np.abs(H[1:] - C[:-1]), np.abs(L[1:] - C[:-1])])
    out = np.full(len(H), np.nan)
    out[n - 1] = tr[:n].mean()
    for i in range(n, len(H)):
        out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def pivots(X, hi):
    """Pine ta.pivothigh/low(src, 5, 5)를 확정 봉(중심 + 5)에 둔다. 왼쪽은 엄격, 오른쪽은 같은 값 허용(structure_ref.py와 같음)."""
    n = len(X)
    out = np.full(n, np.nan)
    for c in range(PIV, n - PIV):
        v = X[c]
        left, right = X[c - PIV:c], X[c + 1:c + PIV + 1]
        if hi and v > left.max() and v >= right.max():
            out[c + PIV] = v
        if (not hi) and v < left.min() and v <= right.min():
            out[c + PIV] = v
    return out


def run_engine(b: pd.DataFrame, conf_t):
    O, H, L, C = (b[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    T = b.index
    n = len(b)
    atr = pine_atr(H, L, C)
    PH, PL = pivots(H, True), pivots(L, False)
    piv = {-1: [], 1: []}          # (ib, y)
    act = {-1: None, 1: None}
    flp = {-1: None, 1: None}
    snaps = [None] * n             # 봉 i 마감 뒤: {d: (TL, est)} 와 flp
    events = []
    nid = [0]

    def log(i, t, kind, what, lv=None):
        events.append(dict(i=i, t=T[i], side="저항(하락선)" if t.d < 0 else "지지(상승선)", line_id=t.id, kind=kind, event=what,
                           line=None if lv is None else round(float(lv), 4), close=C[i],
                           A_t=T[t.ia], A_p=t.ya, B_t=T[t.ib], B_p=t.yb))

    def find_line(d, ib, yb, i):
        a = atr[i]
        for ia, ya in piv[d]:
            gap = ib - ia
            dir_ok = ya > yb if d < 0 else ya < yb
            if not (MIN_GAP <= gap <= MAX_LOOK and dir_ok and abs(yb - ya) / gap <= MAX_SLOPE * a):
                continue
            sl = (yb - ya) / gap
            ks = np.arange(ia + 1, ib)
            lvs = ya + sl * (ks - ia)
            if (H[ks] > lvs).any() if d < 0 else (L[ks] < lvs).any():
                continue
            ks2 = np.arange(ib + 1, i + 1)
            lv2 = ya + sl * (ks2 - ia)
            if (C[ks2] > lv2).any() if d < 0 else (C[ks2] < lv2).any():
                continue
            ks3 = np.arange(ia, ib + 1)
            lv3 = ya + sl * (ks3 - ia)
            wd = max(0.0, float((lv3 - L[ks3]).max() if d < 0 else (H[ks3] - lv3).max()))
            nid[0] += 1
            return TL(nid[0], d, ia, ya, ib, yb, wd, atr[ib])
        return None

    for i in range(n):
        if T[i] >= conf_t and not math.isnan(atr[i]):
            a = atr[i]
            tb, tt = TOL_BK * a, TOL_TK * a
            # 0) 돌파된 선
            for d in (-1, 1):
                f = flp[d]
                if f is not None:
                    lv = f.val(i)
                    if abs(C[i] - lv) > STALE_K * a:
                        flp[d] = None
                        log(i, f, "돌파된 선", "멀어져 지움", lv)
                    else:
                        ev = f.wm.step(O[i], H[i], L[i], C[i], lv, tb, tt)
                        if ev:
                            log(i, f, "돌파된 선", EV_NAME[ev] if ev in (5, 8) else f"{EV_NAME[ev]} → 지움", lv)
                        if ev not in (0, 5, 8):
                            flp[d] = None
            # 1) 활성 선
            for d in (-1, 1):
                t = act[d]
                if t is None:
                    continue
                lv = t.val(i)
                if not t.est:
                    beyond = (C[i] - lv) * (1 if d < 0 else -1)
                    if beyond > a:
                        act[d] = None
                        log(i, t, "작도 중", "확립 전 이탈 → 버림", lv)
                    elif i - t.ib >= PROV:
                        t.est, t.t_est = True, T[i]
                        log(i, t, "확립", "확립", lv)
                else:
                    ev = t.wm.step(O[i], H[i], L[i], C[i], lv, tb, tt)
                    if ev:
                        log(i, t, "확립", EV_NAME[ev], lv)
                    if ev in (6, 7):
                        t.broken = True
                        flp[d] = t
                        act[d] = None
            # 2) 피벗 → 새 선 / 다시 긋기 / 교체
            for d, P in ((-1, PH), (1, PL)):
                pv = P[i]
                if math.isnan(pv):
                    continue
                ib = i - PIV
                cur = act[d]
                if cur is not None and i - cur.ia > MAX_LOOK:
                    log(i, cur, "확립" if cur.est else "작도 중", "기준점 300봉 초과 → 지움", cur.val(i))
                    act[d] = cur = None
                stale = cur is not None and cur.est and abs(C[i] - cur.val(i)) > STALE_K * a
                if cur is None or stale or not cur.est:
                    cand = find_line(d, ib, pv, i)
                    if cand is not None and (cur is None or stale or cand.ia <= cur.ia):
                        if stale:
                            log(i, cur, "확립", "5 ATR 멀어져 교체됨", cur.val(i))
                        act[d] = cand
                        log(i, cand, "작도 중", "새 선" if cur is None else ("교체 선" if stale else "다시 긋기"), cand.val(i))
                piv[d].append((ib, pv))
                piv[d] = [(x, y) for x, y in piv[d] if i - x <= MAX_LOOK + PIV][-40:]
        snaps[i] = {d: (act[d], act[d].est if act[d] is not None else False) for d in (-1, 1)}
        snaps[i]["f"] = {d: flp[d] for d in (-1, 1)}
    return dict(b=b, O=O, H=H, L=L, C=C, T=T, n=n, atr=atr, snaps=snaps, events=events)


def live_line(R, k, d):
    """봉 k 동안 화면에 보이는 확립 선(봉 k-1 마감 상태)."""
    if k == 0 or R["snaps"][k - 1] is None:
        return None
    t, est = R["snaps"][k - 1][d]
    return t if (t is not None and est) else None


def close_line(R, k, d):
    t, est = R["snaps"][k][d]
    return t if (t is not None and est) else None


def in_win(T, w0, w1):
    dd = T.tz_localize(None).normalize()
    return np.asarray((dd >= pd.Timestamp(w0)) & (dd <= pd.Timestamp(w1)))


def fwd(R, k, h):
    j = min(k + h, R["n"] - 1)
    return R["C"][j] / R["C"][k] - 1, (k + h > R["n"] - 1)


def touches(R, w0, w1, shifts=(0,) + SHIFTS):
    """① 닿음 사건. 행: shift(0 = 실제), d, line_id, k, r6, r12, hold6."""
    H, L, C, T = R["H"], R["L"], R["C"], R["T"]
    mask = in_win(T, w0, w1)
    rows = []
    for k in np.nonzero(mask)[0]:
        if k == 0:
            continue
        for d in (-1, 1):
            t = live_line(R, k, d)
            if t is None:
                continue
            sgn = 1 if d > 0 else -1          # 지지 +1(위), 저항 −1(아래)
            for s in shifts:
                off = s * t.atr_b
                lv, lv0 = t.val(k) + off, t.val(k - 1) + off
                if d > 0:
                    hit, clean = L[k] <= lv, L[k - 1] > lv0
                else:
                    hit, clean = H[k] >= lv, H[k - 1] < lv0
                if not (hit and clean):
                    continue
                r = {"shift": s, "d": d, "line_id": t.id, "k": int(k), "t": T[k]}
                for h in HS:
                    v, tr = fwd(R, k, h)
                    r[f"r{h}"] = sgn * v
                    r[f"tr{h}"] = tr
                js = range(k, min(k + 6, R["n"] - 1) + 1)
                r["hold6"] = all((C[j] >= t.val(j) + off) if d > 0 else (C[j] <= t.val(j) + off) for j in js)
                rows.append(r)
    return pd.DataFrame(rows)


def breakouts(R, w0, w1):
    """② 돌파 확정(확립 선 사건 6·7)."""
    rows = []
    T = R["T"]
    for e in R["events"]:
        if e["kind"] == "확립" and e["event"] in (EV_NAME[6], EV_NAME[7]):
            k = e["i"]
            if not in_win(T[k:k + 1], w0, w1)[0]:
                continue
            sgn = 1 if e["side"].startswith("저항") else -1
            r = {"k": k, "t": T[k], "dir": sgn, "line_id": e["line_id"], "ev": e["event"]}
            for h in HS:
                v, tr = fwd(R, k, h)
                r[f"r{h}"] = sgn * v
                r[f"tr{h}"] = tr
            rows.append(r)
    return pd.DataFrame(rows)


def boot_diff(a, b, n=NDRAW):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    ia = RNG.integers(0, len(a), (n, len(a)))
    ib = RNG.integers(0, len(b), (n, len(b)))
    diffs = a[ia].mean(1) - b[ib].mean(1)
    return float((diffs <= 0).mean())


def touch_stats(df, by_sym=None):
    out = {}
    if df is None or df.empty:
        return {"n_real": 0, "note": "닿음 없음"}
    real, plc = df[df["shift"] == 0], df[df["shift"] != 0]
    out["n_real"], out["n_placebo"] = int(len(real)), int(len(plc))
    out["n_real_sup"], out["n_real_res"] = int((real["d"] > 0).sum()), int((real["d"] < 0).sum())
    for h in HS:
        key = f"r{h}"
        out[f"real_{key}"] = float(real[key].mean()) if len(real) else None
        out[f"plc_{key}"] = float(plc[key].mean()) if len(plc) else None
        out[f"diff_{key}"] = (out[f"real_{key}"] - out[f"plc_{key}"]) if len(real) and len(plc) else None
        out[f"p_{key}"] = boot_diff(real[key], plc[key])
        for s in SHIFTS:
            sub = plc[plc["shift"] == s]
            out[f"plc_{key}_shift{s:+d}"] = float(sub[key].mean()) if len(sub) else None
            out[f"n_shift{s:+d}"] = int(len(sub))
    out["real_hold6"] = float(real["hold6"].mean()) if len(real) else None
    out["plc_hold6"] = float(plc["hold6"].mean()) if len(plc) else None
    out["diff_hold6"] = (out["real_hold6"] - out["plc_hold6"]) if len(real) and len(plc) else None
    out["p_hold6"] = boot_diff(real["hold6"].astype(float), plc["hold6"].astype(float))
    if len(real):
        out["real_sum_r6"] = float(real["r6"].sum())
        out["real_comp_r6"] = float(np.prod(1 + real["r6"]) - 1)
        out["real_worst_r6"] = float(real["r6"].min())
        out["real_win_r6"] = float((real["r6"] > 0).mean())
        out["n_trunc_r12"] = int(real["tr12"].sum())
        for c in D.COST_SENS:
            out[f"real_r6_cost{c*100:.2f}%"] = float((real["r6"] - 2 * c).mean())
        sup, res = real[real["d"] > 0], real[real["d"] < 0]
        out["real_r6_sup"] = float(sup["r6"].mean()) if len(sup) else None
        out["real_r6_res"] = float(res["r6"].mean()) if len(res) else None
        psup, pres = plc[plc["d"] > 0], plc[plc["d"] < 0]
        out["plc_r6_sup"] = float(psup["r6"].mean()) if len(psup) else None
        out["plc_r6_res"] = float(pres["r6"].mean()) if len(pres) else None
        out["real_hold6_sup"] = float(sup["hold6"].mean()) if len(sup) else None
        out["real_hold6_res"] = float(res["hold6"].mean()) if len(res) else None
    return out


def brk_stats(runs, bdfs, w0, w1, n=NDRAW):
    """bdfs: {sym: DataFrame}. 대조 = 같은 종목 창 안 아무 봉, 같은 방향."""
    out = {}
    syms = [s for s in bdfs if bdfs[s] is not None and not bdfs[s].empty]
    tot = sum(len(bdfs[s]) for s in syms)
    out["n"] = int(tot)
    if tot == 0:
        out["note"] = "돌파 확정 없음"
        return out
    for h in HS:
        key = f"r{h}"
        real = np.concatenate([bdfs[s][key].to_numpy() for s in syms])
        out[f"real_{key}"] = float(real.mean())
        draws = np.zeros(n)
        for s in syms:
            R = runs[s]
            ks = np.nonzero(in_win(R["T"], w0, w1))[0]
            C = R["C"]
            jj = np.minimum(ks + h, R["n"] - 1)
            base = C[jj] / C[ks] - 1
            dirs = bdfs[s]["dir"].to_numpy()
            pick = RNG.integers(0, len(ks), (n, len(dirs)))
            draws += (base[pick] * dirs[None, :]).sum(1)
        draws /= tot
        out[f"rand_{key}"] = float(draws.mean())
        out[f"diff_{key}"] = out[f"real_{key}"] - out[f"rand_{key}"]
        out[f"p_{key}"] = float((draws >= out[f"real_{key}"]).mean())
    real6 = np.concatenate([bdfs[s]["r6"].to_numpy() for s in syms])
    out["sum_r6"], out["comp_r6"], out["worst_r6"] = float(real6.sum()), float(np.prod(1 + real6) - 1), float(real6.min())
    out["n_up"] = int(sum((bdfs[s]["dir"] > 0).sum() for s in syms))
    out["n_down"] = int(sum((bdfs[s]["dir"] < 0).sum() for s in syms))
    for c in D.COST_SENS:
        out[f"real_r6_cost{c*100:.2f}%"] = float((real6 - 2 * c).mean())
    return out


def usefulness(R, w0, w1):
    T = R["T"]
    ks = np.nonzero(in_win(T, w0, w1))[0]
    res_ids = [getattr(live_line(R, k, -1), "id", None) for k in ks]
    sup_ids = [getattr(live_line(R, k, 1), "id", None) for k in ks]
    chg = lambda ids: int(sum(1 for a, b in zip(ids[:-1], ids[1:]) if a != b))

    def dist(d):
        xs = [abs(R["C"][k] - live_line(R, k, d).val(k)) / R["atr"][k] for k in ks if live_line(R, k, d) is not None]
        return float(np.median(xs)) if xs else None
    return dict(
        bars=int(len(ks)),
        share_any=float(np.mean([(a is not None) or (b is not None) for a, b in zip(res_ids, sup_ids)])),
        share_res=float(np.mean([a is not None for a in res_ids])),
        share_sup=float(np.mean([b is not None for b in sup_ids])),
        share_both=float(np.mean([(a is not None) and (b is not None) for a, b in zip(res_ids, sup_ids)])),
        n_res_lines=len({x for x in res_ids if x is not None}),
        n_sup_lines=len({x for x in sup_ids if x is not None}),
        res_changes=chg(res_ids), sup_changes=chg(sup_ids),
        med_dist_atr_res=dist(-1), med_dist_atr_sup=dist(1),
    )


def lines_csv(R, sym, w0, w1):
    T = R["T"]
    rows = []
    for k in np.nonzero(in_win(T, w0, w1))[0]:
        r = {"sym": sym, "t_et": T[k].strftime("%Y-%m-%d %H:%M"), "open": R["O"][k], "high": R["H"][k], "low": R["L"][k],
             "close": R["C"][k], "atr14": round(float(R["atr"][k]), 4)}
        for d, nm in ((1, "sup"), (-1, "res")):
            t = close_line(R, k, d)
            r[f"{nm}_close"] = round(t.val(k), 4) if t else ""
            r[f"{nm}_id"] = t.id if t else ""
            r[f"{nm}_A_t"] = T[t.ia].strftime("%Y-%m-%d %H:%M") if t else ""
            r[f"{nm}_A_p"] = t.ya if t else ""
            r[f"{nm}_B_t"] = T[t.ib].strftime("%Y-%m-%d %H:%M") if t else ""
            r[f"{nm}_B_p"] = t.yb if t else ""
            tl = live_line(R, k, d)
            r[f"{nm}_live"] = round(tl.val(k), 4) if tl else ""
        rows.append(r)
    return rows


def pct(x, nd=2):
    return "못 잼" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x*100:+.{nd}f}%"


def fp(x):
    return "못 잼" if x is None else f"{x:.3f}"


def main():
    w0, w1 = D.EVAL0, D.EVAL1
    conf_main = pd.Timestamp("2026-06-01", tz=D.ET)
    runs, runs_long, runs_alt, runs_ext = {}, {}, {}, {}
    res = {"indicator": "D 추세선", "pine": "structure_map/structure_map.pine", "bars": "정규장 60분봉(09:30 시작, 15:30~16:00 짧은 봉)",
           "conf_main": "2026-06-01", "diffs_vs_structure_ref": DIFFS, "window": [w0, w1], "cost_base": 0.0}
    all_events, all_lines = [], []
    for s in D.SYMS:
        b = reg_bars(s, 60)
        b0 = D.bars(s, 60, "reg")
        res.setdefault("data_note", {})[s] = f"data.bars 정규장 60분봉 {len(b0)}개 중 조기 폐장일 13:00 뒤 봉 {len(b0) - len(b)}개를 뺐다"
        runs[s] = run_engine(b, conf_main)
        runs_long[s] = run_engine(b, b.index[0])
        last_t = b.index[-1]
        runs_alt[s] = run_engine(b, last_t - pd.Timedelta(days=CALC_D))
        e = D.bars(s, 60, "ext")
        runs_ext[s] = run_engine(e, conf_main)
        for ev in runs[s]["events"]:
            x = dict(ev)
            x["sym"] = s
            x["t"] = x["t"].strftime("%Y-%m-%d %H:%M")
            x["A_t"] = x["A_t"].strftime("%Y-%m-%d %H:%M")
            x["B_t"] = x["B_t"].strftime("%Y-%m-%d %H:%M")
            del x["i"]
            all_events.append(x)
        all_lines += lines_csv(runs[s], s, w0, w1)
        print(s, "events", len(runs[s]["events"]), flush=True)

    # 계산 기간 시작 민감도(06-01 대 마지막 봉 −180일, 전 구간 시작): 11/2~12/8 확립 선 값이 같은가
    rob = {}
    for s in D.SYMS:
        R0 = runs[s]
        ks = np.nonzero(in_win(R0["T"], w0, w1))[0]
        for nm, R1 in (("alt_180d", runs_alt[s]), ("long_2025-12-10", runs_long[s])):
            diff = 0
            for k in ks:
                for d in (-1, 1):
                    a, c = close_line(R0, k, d), close_line(R1, k, d)
                    va, vc = (a.val(k) if a else None), (c.val(k) if c else None)
                    if (va is None) != (vc is None) or (va is not None and abs(va - vc) > 1e-9):
                        diff += 1
            rob[f"{s}_{nm}"] = f"11/2~12/8 봉×방향 {2*len(ks)}칸 중 다른 칸 {diff}"
    res["conf_start_robustness"] = rob

    pd.DataFrame(all_lines).to_csv(os.path.join(OUT, "tline_lines.csv"), index=False, encoding="utf-8-sig")
    ev_df = pd.DataFrame(all_events)
    ev_df = ev_df[["sym", "t", "side", "line_id", "kind", "event", "line", "close", "A_t", "A_p", "B_t", "B_p"]]
    ev_df.to_csv(os.path.join(OUT, "tline_events.csv"), index=False, encoding="utf-8-sig")

    def block(rr, a0, a1, do_brk=True):
        tdf = {s: touches(rr[s], a0, a1) for s in D.SYMS}
        allt = pd.concat([tdf[s].assign(sym=s) for s in D.SYMS if not tdf[s].empty], ignore_index=True) if any(not tdf[s].empty for s in D.SYMS) else pd.DataFrame()
        o = {"touch_pooled": touch_stats(allt), "touch_by_sym": {s: touch_stats(tdf[s]) for s in D.SYMS}}
        if do_brk:
            bdf = {s: breakouts(rr[s], a0, a1) for s in D.SYMS}
            o["brk_pooled"] = brk_stats(rr, bdf, a0, a1)
            o["brk_by_sym"] = {s: brk_stats({s: rr[s]}, {s: bdf[s]}, a0, a1) for s in D.SYMS}
        return o, allt

    main_blk, main_t = block(runs, w0, w1)
    res["main"] = main_blk
    res["context_2026-06-01_10-30"], _ = block(runs, "2026-06-01", "2026-10-30")
    res["recent_q_2026-09-01_12-08"], _ = block(runs, D.RECENT_Q, w1)
    res["long_run_2026-01-02_10-30"], _ = block(runs_long, D.Y2026, "2026-10-30")
    months = {}
    for m in range(1, 13):
        a0 = f"2026-{m:02d}-01"
        a1 = (pd.Timestamp(a0) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
        if m == 12:
            a1 = w1
        blk, _ = block(runs_long, a0, a1)
        tp, bp = blk["touch_pooled"], blk["brk_pooled"]
        months[f"2026-{m:02d}"] = dict(n_touch=tp.get("n_real", 0), real_r6=tp.get("real_r6"), plc_r6=tp.get("plc_r6"), diff_r6=tp.get("diff_r6"),
                                       hold_real=tp.get("real_hold6"), hold_plc=tp.get("plc_hold6"),
                                       n_brk=bp.get("n", 0), brk_r6=bp.get("real_r6"), brk_rand_r6=bp.get("rand_r6"))
    res["monthly_long_run"] = months
    ext_blk, _ = block(runs_ext, w0, w1, do_brk=False)
    res["ext_60m_touch_main"] = ext_blk
    res["usefulness_nov"] = {s: usefulness(runs[s], "2026-11-02", "2026-11-30") for s in D.SYMS}
    res["usefulness_window"] = {s: usefulness(runs[s], w0, w1) for s in D.SYMS}
    if not main_t.empty:
        rt = main_t[main_t["shift"] == 0].copy()
        rt["t"] = rt["t"].dt.strftime("%Y-%m-%d %H:%M")
        res["main_real_touches"] = rt[["sym", "t", "d", "line_id", "r6", "r12", "hold6", "tr12"]].round(5).to_dict("records")

    # 판정(BRIEF §3)
    tp = main_blk["touch_pooled"]
    bp = main_blk["brk_pooled"]
    same_dir = {h: sum(1 for s in D.SYMS if (main_blk["touch_by_sym"][s].get(f"diff_r{h}") or 0) > 0) for h in HS}
    same_hold = sum(1 for s in D.SYMS if (main_blk["touch_by_sym"][s].get("diff_hold6") or 0) > 0)
    brk_dir = {h: sum(1 for s in D.SYMS if (main_blk["brk_by_sym"][s].get(f"diff_r{h}") or 0) > 0) for h in HS}
    res["verdict_inputs"] = dict(touch_same_dir_r6=same_dir[6], touch_same_dir_r12=same_dir[12], hold_same_dir=same_hold,
                                 brk_same_dir_r6=brk_dir[6], brk_same_dir_r12=brk_dir[12])
    with open(os.path.join(OUT, "tline.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)

    # 요약
    L = ["지표 D 추세선 — 11/2~12/8 점검 (정규장 60분봉, 비용 0%)", ""]
    L.append(f"① 닿음 4종목 합: 실제 {tp['n_real']}건(지지 {tp.get('n_real_sup')}·저항 {tp.get('n_real_res')}), 위약 {tp.get('n_placebo')}건")
    for h in HS:
        L.append(f"  {h}봉: 실제 {pct(tp.get(f'real_r{h}'))} 위약 {pct(tp.get(f'plc_r{h}'))} 차이 {pct(tp.get(f'diff_r{h}'))} p {fp(tp.get(f'p_r{h}'))} / 같은 방향 종목 {same_dir[h]}/4")
    L.append(f"  선 지킨 비율: 실제 {pct(tp.get('real_hold6'),1)} 위약 {pct(tp.get('plc_hold6'),1)} 차이 {pct(tp.get('diff_hold6'),1)} p {fp(tp.get('p_hold6'))} / 같은 방향 {same_hold}/4")
    L.append(f"  위약 이동별 6봉: " + ", ".join(f"{s:+d}ATR {pct(tp.get(f'plc_r6_shift{s:+d}'))}(n{tp.get(f'n_shift{s:+d}')})" for s in SHIFTS))
    L.append(f"  실제 6봉 합 {pct(tp.get('real_sum_r6'))} 복리 {pct(tp.get('real_comp_r6'))} 최악 {pct(tp.get('real_worst_r6'))} 승률 {pct(tp.get('real_win_r6'),0)}; 편도 0.1% {pct(tp.get('real_r6_cost0.10%'))} 0.25% {pct(tp.get('real_r6_cost0.25%'))}")
    for s in D.SYMS:
        x = main_blk["touch_by_sym"][s]
        L.append(f"  {s}: {x.get('n_real')}건 6봉 실제 {pct(x.get('real_r6'))} 위약 {pct(x.get('plc_r6'))} p {fp(x.get('p_r6'))} | 12봉 {pct(x.get('real_r12'))} 대 {pct(x.get('plc_r12'))} | 지킴 {pct(x.get('real_hold6'),0)} 대 {pct(x.get('plc_hold6'),0)} | 합 {pct(x.get('real_sum_r6'))} 최악 {pct(x.get('real_worst_r6'))}")
    L.append("")
    L.append(f"② 돌파 확정 4종목 합: {bp['n']}건(위 {bp.get('n_up')}·아래 {bp.get('n_down')})")
    for h in HS:
        L.append(f"  {h}봉: 실제 {pct(bp.get(f'real_r{h}'))} 아무 봉 {pct(bp.get(f'rand_r{h}'))} 차이 {pct(bp.get(f'diff_r{h}'))} p {fp(bp.get(f'p_r{h}'))} / 같은 방향 {brk_dir[h]}/4")
    for s in D.SYMS:
        x = main_blk["brk_by_sym"][s]
        L.append(f"  {s}: {x.get('n')}건 6봉 {pct(x.get('real_r6'))} 대 {pct(x.get('rand_r6'))} p {fp(x.get('p_r6'))} | 12봉 {pct(x.get('real_r12'))} 대 {pct(x.get('rand_r12'))}")
    L.append("")
    for nm in ("context_2026-06-01_10-30", "long_run_2026-01-02_10-30", "recent_q_2026-09-01_12-08"):
        c = res[nm]
        t_, b_ = c["touch_pooled"], c["brk_pooled"]
        L.append(f"맥락 {nm}: ① {t_.get('n_real')}건 6봉 {pct(t_.get('real_r6'))} 대 위약 {pct(t_.get('plc_r6'))} p {fp(t_.get('p_r6'))}, 12봉 {pct(t_.get('real_r12'))} 대 {pct(t_.get('plc_r12'))}, 지킴 {pct(t_.get('real_hold6'),0)} 대 {pct(t_.get('plc_hold6'),0)} | ② {b_.get('n')}건 6봉 {pct(b_.get('real_r6'))} 대 {pct(b_.get('rand_r6'))} p {fp(b_.get('p_r6'))}")
    L.append("달별(전 구간 계산, ① 6봉 실제−위약 / ② 6봉 실제 대 아무 봉):")
    for m, v in months.items():
        L.append(f"  {m}: ① {v['n_touch']}건 {pct(v['diff_r6'])} (지킴 {pct(v['hold_real'],0)} 대 {pct(v['hold_plc'],0)}) | ② {v['n_brk']}건 {pct(v['brk_r6'])} 대 {pct(v['brk_rand_r6'])}")
    et = res["ext_60m_touch_main"]["touch_pooled"]
    L.append(f"보조 연장 60분봉 ①: {et.get('n_real')}건 6봉 {pct(et.get('real_r6'))} 대 위약 {pct(et.get('plc_r6'))} p {fp(et.get('p_r6'))}, 12봉 {pct(et.get('real_r12'))} 대 {pct(et.get('plc_r12'))}, 지킴 {pct(et.get('real_hold6'),0)} 대 {pct(et.get('plc_hold6'),0)}")
    L.append("")
    L.append("11월 화면(정규장 60분봉, live 확립 선):")
    for s, u in res["usefulness_nov"].items():
        L.append(f"  {s}: 봉 {u['bars']} 중 선 있음 {u['share_any']*100:.0f}% (지지 {u['share_sup']*100:.0f}% 저항 {u['share_res']*100:.0f}% 둘 다 {u['share_both']*100:.0f}%), 확립 선 지지 {u['n_sup_lines']}개·저항 {u['n_res_lines']}개, 바뀜 지지 {u['sup_changes']}·저항 {u['res_changes']}번, 종가와 거리 중앙값 지지 {fp(u['med_dist_atr_sup'])}·저항 {fp(u['med_dist_atr_res'])} ATR")
    L.append("")
    L.append("트레이딩뷰 서버 대조(2026-12-09, 이 Pine 엔진에 확립 선 기준점 가격만 plot을 더해 AMEX:SOXL·SOXS 1h 정규장 실행): 11/2~12/8 SOXL 179봉·SOXS 179봉 × 지지·저항 확립 선 있음/없음과 기준점 가격 전부 일치(가격 차 ≤ 0.01 = 자료 출처 틱 차이). KORU·MU는 MCP 일일 한도로 못 잼(검토자 몫).")
    L.append("계산 기간 시작 민감도: " + "; ".join(f"{k} {v}" for k, v in rob.items()))
    L.append("structure_ref.py 대비 Pine 차이: " + " | ".join(DIFFS))
    with open(os.path.join(OUT, "tline_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
