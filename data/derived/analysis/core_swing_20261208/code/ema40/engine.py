"""40분봉 EMA 교차 단타 엔진 (갈래 A3 'ema40', 2026-12-08). 다른 갈래가 import 한다.

사용자 규칙: 40분봉에서 종가가 EMA60 아래인 종목의 EMA10이 EMA25를 위로 교차하면 매수,
EMA10 < EMA25*(1-0.005)면 매도. 이웃 조합은 cfg로 바꾼다.

API
    trades(sym, cfg, member=None) -> DataFrame
        [symbol, entry_sig, entry_fill, entry_px, exit_sig, exit_fill, exit_px, reason, bars_held,
         gross, cost, net, entry_ext, exit_ext, delayed]  (+ exit_delayed, entry_bar, exit_bar)
    cfg 키: sess('reg'|'ext'), L, F, S, cond('B'|'BB'|'N'|'A'), d, stop(None|비율), maxhold(None|정규장 수), exe('X0'|'X1')
    member(sym, 'YYYY-MM-DD') -> bool : 진입 신호(봉 완성일, ET)만 거른다(시점 종목군).

정의(설계서 고정)
- 교차: 완성봉 t에서 EMAF[t]>EMAS[t] 이고 EMAF[t-1]<=EMAS[t-1].
- cond B: Close[t]<EMAL[t] / BB: Close·EMAF·EMAS 모두 < EMAL / N: 조건 없음 / A: Close[t]>EMAL[t].
- 청산 신호(보유 중 완성봉 t): EMAF[t] < EMAS[t]*(1-d). 한 종목 한 포지션, 추가 매수 없음, 청산 뒤 새 교차가 있어야 재진입.
- 진입 신호는 2026-01-02 이후 봉만(2025-12-10~12-31은 EMA 예열).
- 체결: 신호는 봉 'end'에만 안다. X0 = end 이후 첫 1분봉 시가(sess=reg면 정규장 분만, ext면 04:00~20:00 전부).
  X1 = end 이후 첫 1분봉 중 04:00~20:00 ET 이고 한국시간 08:00~24:00(common.awake)인 분.
  대기 중인 진입 주문은 체결 전(신호 시각 <= 체결 시각)에 청산 신호가 나오면 취소한다.
  대기 중인 청산 주문은 체결 전에 진입 신호(교차+cond, 종목군 무관)가 나오면 취소하고 다음 청산 신호까지 보유한다.
  maxhold 청산은 취소하지 않는다. X0에서도 같은 규칙을 쓰지만 사실상 일어나지 않는다.
- 손절(stop): 진입가*(1-stop)에 미리 건 스탑. 진입 체결 다음 분부터 청산 체결 전 분까지 정규장 1분봉 저가로 닿으면
  min(그 분 시가, 스탑가)에 체결(자는 동안에도 체결). 정규장 비용.
- maxhold: 진입 체결 뒤 정규장 N번이 마감(그날 마지막 정규장 분+1분)하면 그 시각 이후 첫 허용 분 시가에 청산.
- 자료 끝까지 열린 거래: 마지막 정규장 1분봉 종가로 평가(reason 'mtm').
- 비용: 체결 분이 정규장이면 common.COST_REG, 아니면 COST_EXT(편도). net = 청산가(1-cx)/(진입가(1+ce)) - 1.
- delayed(X1): 깨어 있는 시간 제약 때문에 '04:00~20:00 첫 분'보다 늦게 체결된 진입. X0은 항상 False.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402

CACHE = os.path.join(C.CACHE, "ema40")
INF = np.int64(2 ** 62)
NS_DAY = 86_400_000_000_000
FIRST_DAY = int(pd.Timestamp(C.FIRST).value // NS_DAY)
REASONS = {1: "signal", 2: "maxhold", 3: "stop", 4: "mtm"}
CONDS = ("B", "BB", "N", "A")


@dataclass(frozen=True)
class Cfg:
    sess: str = "reg"
    L: int = 60
    F: int = 10
    S: int = 25
    cond: str = "B"
    d: float = 0.005
    stop: float | None = None
    maxhold: int | None = None
    exe: str = "X0"

    @property
    def cid(self) -> str:
        return (f"{self.sess}_L{self.L}_F{self.F}S{self.S}_{self.cond}_d{self.d:g}"
                f"_s{'None' if not self.stop else f'{self.stop:g}'}_mh{self.maxhold or 'None'}_{self.exe}")


USER_RULE = Cfg()


def as_cfg(cfg) -> Cfg:
    if isinstance(cfg, Cfg):
        return cfg
    return Cfg(**{k: v for k, v in dict(cfg).items() if k in Cfg.__dataclass_fields__})


# ───────────────────────── 자료 준비 ─────────────────────────
def _ns(idx) -> np.ndarray:
    """DatetimeIndex -> int64 나노초(pandas 3은 us·ms 단위를 쓸 수 있어 ns로 맞춘다)."""
    return pd.DatetimeIndex(idx).as_unit("ns").asi8.astype(np.int64)


def _naive_et_ns(idx) -> np.ndarray:
    return _ns(pd.DatetimeIndex(idx).tz_convert(C.ET).tz_localize(None))


def _next_true(mask: np.ndarray) -> np.ndarray:
    """nxt[i] = i 이상에서 mask가 True인 첫 위치(없으면 len). 길이 len+1."""
    n = len(mask)
    pos = np.flatnonzero(mask)
    out = np.full(n + 1, n, np.int64)
    j = np.searchsorted(pos, np.arange(n))
    ok = j < len(pos)
    out[:n][ok] = pos[j[ok]]
    return out


def minute_arrays(sym: str, d: pd.DataFrame | None = None) -> dict:
    """1분봉 배열. d를 주면(시점 확인 시험의 잘린 자료) 캐시를 쓰지 않는다."""
    path = os.path.join(CACHE, f"min_{sym}.npz")
    if d is None and os.path.exists(path):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    src = C.minute(sym) if d is None else d
    idx = pd.DatetimeIndex(src.index)
    mod = idx.hour * 60 + idx.minute
    out = {
        "mts": _ns(idx.tz_convert("UTC").tz_localize(None)),
        "mop": src["Open"].to_numpy(float),
        "mlo": src["Low"].to_numpy(float),
        "mcl": src["Close"].to_numpy(float),
        "mreg": np.asarray((mod >= C.REG_OPEN) & (mod < C.REG_CLOSE)),
    }
    out["mday"] = (_naive_et_ns(idx) // NS_DAY).astype(np.int64)
    ext = np.asarray((mod >= C.EXT_OPEN) & (mod < C.EXT_CLOSE))
    out["nxt_reg"] = _next_true(out["mreg"])
    out["nxt_ext"] = _next_true(ext)
    out["nxt_x1"] = _next_true(ext & C.awake(idx))
    reg_ts = out["mts"][out["mreg"]]
    reg_day = out["mday"][out["mreg"]]
    if len(reg_ts):
        last = np.r_[reg_day[1:] != reg_day[:-1], True]
        out["close_ts"] = reg_ts[last] + 60_000_000_000
        out["mtm_idx"] = np.array([np.flatnonzero(out["mreg"])[-1]])
    else:
        out["close_ts"] = np.zeros(0, np.int64)
        out["mtm_idx"] = np.array([len(out["mts"]) - 1])
    if d is None:
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, **out)
    return out


def bar_arrays(sym: str, sess: str, b: pd.DataFrame | None = None) -> dict:
    """40분봉 배열(common.bars). EMA는 필요할 때 ema()로 계산해 'ema' 사전에 쌓는다."""
    if b is None:
        b = C.bars(sym, 40, sess)
    return {
        "be": _ns(pd.DatetimeIndex(b["end"]).tz_convert("UTC").tz_localize(None)),
        "bday": _ns(b["date"]) // NS_DAY,
        "close": b["Close"].to_numpy(float),
        "_close_s": b["Close"].reset_index(drop=True),
        "ema": {},
    }


def ema_of(B: dict, n: int) -> np.ndarray:
    if n not in B["ema"]:
        B["ema"][n] = C.ema(B["_close_s"], n).to_numpy(float)
    return B["ema"][n]


def signal_masks(B: dict, F: int, S: int, L: int, cond: str) -> np.ndarray:
    """교차 & 추세 조건(종목군·시작일 거르기 전)."""
    ef, es = ema_of(B, F), ema_of(B, S)
    cross = np.zeros(len(ef), bool)
    cross[1:] = (ef[1:] > es[1:]) & (ef[:-1] <= es[:-1])
    if cond == "N":
        return cross
    el, c = ema_of(B, L), B["close"]
    if cond == "B":
        return cross & (c < el)
    if cond == "BB":
        return cross & (c < el) & (ef < el) & (es < el)
    if cond == "A":
        return cross & (c > el)
    raise ValueError(cond)


def exit_mask(B: dict, F: int, S: int, d: float) -> np.ndarray:
    return ema_of(B, F) < ema_of(B, S) * (1 - d)


# ───────────────────────── 핵심 시뮬레이션(numba) ─────────────────────────
@njit(cache=True)
def _sim(be, ent, exs, opp, mts, mop, mlo, mcl, mreg, nxt_fill, nxt_ext, close_ts,
         stop, mh, mtm_idx, cost_reg, cost_ext, check_delay):
    nb = be.size
    nm = mts.size
    BIG = np.int64(2 ** 62)
    cap = 16
    for t in range(nb):
        if ent[t]:
            cap += 1
    e_bar = np.empty(cap, np.int64)
    e_m = np.empty(cap, np.int64)
    x_bar = np.empty(cap, np.int64)
    x_sig = np.empty(cap, np.int64)
    x_m = np.empty(cap, np.int64)
    e_px = np.empty(cap, np.float64)
    x_px = np.empty(cap, np.float64)
    rsn = np.empty(cap, np.int64)
    dly = np.empty(cap, np.bool_)
    xdly = np.empty(cap, np.bool_)
    held = np.empty(cap, np.int64)
    ce_a = np.empty(cap, np.float64)
    cx_a = np.empty(cap, np.float64)
    n = 0
    i = 0
    while i < nb:
        if not ent[i]:
            i += 1
            continue
        m0 = np.searchsorted(mts, be[i])
        if m0 >= nm:
            break
        mf = nxt_fill[m0]
        if mf >= nm:
            break
        tf = mts[mf]
        k = i + 1
        canc = False
        while k < nb and be[k] <= tf:
            if exs[k]:
                canc = True
                break
            k += 1
        if canc:
            i = k + 1
            continue
        epx = mop[mf]
        tmh = BIG
        if mh > 0:
            c = np.searchsorted(close_ts, tf, side="right")
            if c + mh - 1 < close_ts.size:
                tmh = close_ts[c + mh - 1]
        rs = 0
        mx = -1
        xs = BIG
        xb = -1
        xd = False
        while True:
            while k < nb and not exs[k]:
                k += 1
            tsig = be[k] if k < nb else BIG
            if tmh <= tsig:
                trig = tmh
                rs = 2
            else:
                trig = tsig
                rs = 1
            if trig >= BIG:
                rs = 4
                break
            mx0 = np.searchsorted(mts, trig)
            if mx0 >= nm:
                rs = 4
                break
            mx = nxt_fill[mx0]
            if mx >= nm:
                rs = 4
                break
            if rs == 1:
                k2 = k + 1
                c2 = False
                while k2 < nb and be[k2] <= mts[mx]:
                    if opp[k2]:
                        c2 = True
                        break
                    k2 += 1
                if c2:
                    k = k2 + 1
                    continue
                xb = k
            xs = trig
            xd = check_delay and (mx != nxt_ext[mx0])
            break
        if rs == 4:
            mx = mtm_idx if mtm_idx > mf else nm - 1
            xs = BIG
            xb = -1
            xd = False
            xpx = mcl[mx]
            lim = mx + 1
        else:
            xpx = mop[mx]
            lim = mx
        if stop > 0.0:
            sp = epx * (1.0 - stop)
            for j in range(mf + 1, lim):
                if mreg[j] and mlo[j] <= sp:
                    xpx = mop[j] if mop[j] < sp else sp
                    mx = j
                    rs = 3
                    xs = mts[j]
                    xb = -1
                    xd = False
                    break
        ce = cost_reg if mreg[mf] else cost_ext
        cx = cost_reg if mreg[mx] else cost_ext
        e_bar[n] = i
        e_m[n] = mf
        x_bar[n] = xb
        x_sig[n] = xs
        x_m[n] = mx
        e_px[n] = epx
        x_px[n] = xpx
        rsn[n] = rs
        dly[n] = check_delay and (mf != nxt_ext[m0])
        xdly[n] = xd
        held[n] = np.searchsorted(be, mts[mx], side="right") - np.searchsorted(be, tf, side="right")
        ce_a[n] = ce
        cx_a[n] = cx
        n += 1
        if rs == 4:
            break
        nxt = np.searchsorted(be, mts[mx], side="right")
        i = nxt if nxt > i + 1 else i + 1
    return (e_bar[:n], e_m[:n], x_bar[:n], x_sig[:n], x_m[:n], e_px[:n], x_px[:n], rsn[:n],
            dly[:n], xdly[:n], held[:n], ce_a[:n], cx_a[:n])


def simulate(M: dict, B: dict, cfg: Cfg, member_bar: np.ndarray | None = None,
             cost_reg: float = C.COST_REG, cost_ext: float = C.COST_EXT) -> dict:
    """배열 수준 실행(그리드용). member_bar: 봉별 종목군 여부(None이면 전부)."""
    sig = signal_masks(B, cfg.F, cfg.S, cfg.L, cfg.cond)
    ent = sig & (B["bday"] >= FIRST_DAY)
    if member_bar is not None:
        ent = ent & member_bar
    exs = exit_mask(B, cfg.F, cfg.S, cfg.d)
    return simulate_masks(M, B, ent, exs, sig, cfg, cost_reg, cost_ext)


def simulate_masks(M, B, ent, exs, opp, cfg: Cfg, cost_reg=C.COST_REG, cost_ext=C.COST_EXT) -> dict:
    if cfg.exe == "X1":
        nxt = M["nxt_x1"]
    elif cfg.exe == "X0":
        nxt = M["nxt_reg"] if cfg.sess == "reg" else M["nxt_ext"]
    else:
        raise ValueError(cfg.exe)
    r = _sim(B["be"], ent, exs, opp, M["mts"], M["mop"], M["mlo"], M["mcl"], M["mreg"], nxt, M["nxt_ext"],
             M["close_ts"], float(cfg.stop or 0.0), int(cfg.maxhold or 0), int(M["mtm_idx"][0]),
             float(cost_reg), float(cost_ext), cfg.exe == "X1")
    keys = ("e_bar", "e_m", "x_bar", "x_sig", "x_m", "e_px", "x_px", "reason", "delayed", "x_delayed",
            "bars_held", "ce", "cx")
    out = dict(zip(keys, r))
    out["gross"] = out["x_px"] / out["e_px"] - 1
    out["net"] = out["x_px"] * (1 - out["cx"]) / (out["e_px"] * (1 + out["ce"])) - 1
    return out


# ───────────────────────── 공개 API ─────────────────────────
def _ts(ns: np.ndarray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(ns, unit="ns")).tz_localize("UTC").tz_convert(C.ET)


def member_mask(B: dict, sym: str, member) -> np.ndarray | None:
    if member is None:
        return None
    days = np.unique(B["bday"])
    ok = {int(x): bool(member(sym, str(pd.Timestamp(int(x) * NS_DAY).date()))) for x in days}
    return np.array([ok[int(x)] for x in B["bday"]], bool)


COLUMNS = ["symbol", "entry_sig", "entry_fill", "entry_px", "exit_sig", "exit_fill", "exit_px", "reason",
           "bars_held", "gross", "cost", "net", "entry_ext", "exit_ext", "delayed"]


def to_frame(sym: str, M: dict, B: dict, r: dict) -> pd.DataFrame:
    xs = r["x_sig"].copy()
    xs_ts = _ts(np.where(xs >= INF, 0, xs))
    exit_sig = pd.Series(xs_ts).where(xs < INF)
    df = pd.DataFrame({
        "symbol": sym,
        "entry_sig": _ts(B["be"][r["e_bar"]]),
        "entry_fill": _ts(M["mts"][r["e_m"]]),
        "entry_px": r["e_px"],
        "exit_sig": exit_sig.to_numpy(),
        "exit_fill": _ts(M["mts"][r["x_m"]]),
        "exit_px": r["x_px"],
        "reason": [REASONS[int(x)] for x in r["reason"]],
        "bars_held": r["bars_held"],
        "gross": r["gross"],
        "cost": r["gross"] - r["net"],
        "net": r["net"],
        "entry_ext": ~M["mreg"][r["e_m"]],
        "exit_ext": ~M["mreg"][r["x_m"]],
        "delayed": r["delayed"],
        "exit_delayed": r["x_delayed"],
        "entry_bar": r["e_bar"],
        "exit_bar": r["x_bar"],
    })
    return df


def trades(sym: str, cfg, member=None, *, minute_df: pd.DataFrame | None = None,
           bars_df: pd.DataFrame | None = None, cost_reg: float = C.COST_REG,
           cost_ext: float = C.COST_EXT) -> pd.DataFrame:
    """한 종목 거래 목록. minute_df/bars_df는 시점 확인 시험용(잘린 자료)."""
    cfg = as_cfg(cfg)
    M = minute_arrays(sym, minute_df)
    B = bar_arrays(sym, cfg.sess, bars_df)
    if len(M["mts"]) == 0 or len(B["be"]) < 3:
        return pd.DataFrame(columns=COLUMNS)
    r = simulate(M, B, cfg, member_mask(B, sym, member), cost_reg, cost_ext)
    return to_frame(sym, M, B, r)


def universe_member(name: str):
    """종목군 이름 -> member(sym, day) 함수. U_T, U_B, U_AI, U_R12(cache/ema40/r12.json 필요)."""
    if name == "U_T":
        return lambda s, day: s in C.time_members(day)
    if name == "U_B":
        return lambda s, day: s in C.both_members(day)
    if name == "U_AI":
        ai = set(C.ai_us())
        return lambda s, day: s in ai
    if name == "U_R12":
        r12 = load_r12()
        return lambda s, day: s in r12.get(day, ())
    raise ValueError(name)


def load_r12() -> dict[str, set]:
    """세션일 -> 그 주 리밸런스의 잔차 모멘텀 상위 12(7종목 규칙 n+buffer)."""
    import json
    path = os.path.join(CACHE, "r12.json")
    if not os.path.exists(path):
        build_r12()
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: set(v) for k, v in raw["by_day"].items()}


def build_r12() -> dict:
    import json
    from desk import strategies as S
    book = S.load_book(through=C.END)
    by_week, by_day = {}, {}
    prev = None
    for k, day in enumerate(book.days):
        if day < "2025-12-01":
            prev = day
            continue
        wk = S.iso_week(day)
        if prev is None or wk != S.iso_week(prev) or wk not in by_week:
            if wk not in by_week:
                pdf, ranked = S.momentum_ranking(book, k, day)
                by_week[wk] = {"rebalance": day, "pdf": pdf, "top12": [r["ticker"] for r in ranked[:12]]}
        by_day[day] = by_week[wk]["top12"]
        prev = day
    out = {"by_day": by_day, "weeks": {f"{a}-W{b:02d}": v for (a, b), v in by_week.items()}}
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(CACHE, "r12.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return out
