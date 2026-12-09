"""r1_soxs.pine(트레이딩뷰 R1 매수·매도 지표)를 줄 단위로 옮긴 파이썬 판 (2026-12-09).

목적: 트레이딩뷰 지표가 연구 엔진의 R1(SOXL 40분 24시간, k=2, SOXX<EMA20, ±5%, 다음 날 종가, 한국 08~24시)과
같은 거래를 내는지 연구 자료로 확인한다. Pine 은 5분봉 하위 봉을 시간순으로 한 줄로 합쳐 처리하므로, 여기서도
SOXL·SOXS 5분봉을 시간순으로 합쳐 같은 순서·같은 규칙으로 처리한다(차트 봉 크기와 무관).

simulate(...) 의 session 인자로 트레이딩뷰 차트가 보는 봉만 남긴다:
  '24h'  모든 5분봉(연구 자료 = 23시간 세션 차트)
  'ext'  04:00~20:00 ET 만(트레이딩뷰 '연장 거래 시간' 차트, 야간 봉 없음)
  'reg'  정규장만(MCP 계산 서버·연장 꺼진 차트)
사용: py r1_pine_port.py   → ../results/r1_pine_port.json (엔진 R1 원장과 거래 단위 대조, 세션별 성적)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

ET = "America/New_York"
MIN = 60_000_000_000          # ns
P5, P40 = 5 * MIN, 40 * MIN
LS_RES = HERE.parents[1] / "soxl_soxs_longshort_20261208"
OUT = E.RESULTS / "r1_pine_port.json"
START_T = pd.Timestamp("2026-01-01 20:00", tz=ET).value   # Pine 기본 '매매·성적 시작 시각'


def calendar_sets():
    days, opens, closes, _ = E.calendar()
    close_of = {str(d): int(c) for d, c in zip(days.astype("datetime64[D]").astype(str), closes)}
    return close_of


CLOSE_OF = calendar_sets()


def et_parts(t_ns):
    ts = pd.Timestamp(int(t_ns), tz="UTC").tz_convert(ET)
    return ts


def et_min(t_ns):
    ts = et_parts(t_ns)
    return ts.hour * 60 + ts.minute


def is_kst(t_ns):
    h = (int(t_ns) // (60 * MIN)) % 24
    return h >= 23 or h < 15


def close_of_date(d):
    """ET 날짜 문자열 → 그 날 정규장 종가 시각(ns). 거래일이 아니면 None."""
    return CLOSE_OF.get(d)


def deadline_of(t_entry, n):
    """Pine deadlineOf: 매수 뒤 (n+1)번째 정규장 종가."""
    d = et_parts(t_entry).normalize()
    ds = str(d.date())
    c = close_of_date(ds)
    if c is None or c - 5 * MIN <= t_entry:
        d = d + pd.Timedelta(days=1)
        while close_of_date(str(d.date())) is None:
            d = d + pd.Timedelta(days=1)
    k = 0
    while k < n:
        d = d + pd.Timedelta(days=1)
        while close_of_date(str(d.date())) is None:
            d = d + pd.Timedelta(days=1)
        k += 1
    return close_of_date(str(d.date()))


def soxx_premise_fn(source="yf", ema_len=20):
    """신호 시각 t → SOXX 마지막 완성 일봉 종가 < EMA. source='yf' 연구 일봉, 또는 (dates, close) 튜플."""
    if source == "yf":
        c = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXX"].dropna()
        dates = pd.Index(c.index).astype(str).str[:10]
        v = c.to_numpy(float)
    else:
        dates, v = source
    ema = E.ema(v, ema_len)
    known = np.array([close_of_date(d) if close_of_date(d) is not None else pd.Timestamp(f"{d} 16:00", tz=ET).value
                      for d in dates], dtype=np.int64)
    below = v < ema

    def f(t):
        j = np.searchsorted(known, t, side="right") - 1
        return bool(j >= 0 and below[j])
    return f


def bars5(sym, session):
    b = E.base5(sym)
    keep = np.ones(len(b["t"]), bool)
    if session == "ext":
        keep = b["ph"] != E.OVERNIGHT
    elif session == "reg":
        keep = b["ph"] == E.REGULAR
    return {k: b[k][keep] for k in ("t", "o", "h", "l", "c", "wall")}


def simulate(session="24h", k_run=2, sl=0.05, tp=0.05, cap_n=1, cost=0.0, kst_only=True, use_reg=True,
             premise=None, start_t=START_T, end_t=None, clean0400=True):
    """Pine 메인 루프와 같은 순서. 반환: 거래 DataFrame(entry_t, entry_px, exit_t, exit_px, ret, how, sig_t)."""
    premise = premise or soxx_premise_fn()
    L, S = bars5("SOXL", session), bars5("SOXS", session)
    if end_t is not None:
        L = {k: v[L["t"] < end_t] for k, v in L.items()}
        S = {k: v[S["t"] < end_t] for k, v in S.items()}
    nL, nS = len(L["t"]), len(S["t"])
    i = j = 0
    b_start = None
    bO = bC = None
    run = 0
    pend_sig = None
    pend_bump = False
    in_pos = False
    ePx = eRaw = eT = dlT = None
    free_at = 0
    prevLC = prevSC = None
    prevLT = prevST = None
    trades, cur = [], None

    def finalize(o, c, run_in, t_end):
        r = run_in + 1 if c < o else 0
        ok = r == k_run and (not use_reg or premise(t_end)) and (not kst_only or is_kst(t_end))
        return r, ok

    while i < nL or j < nS:
        tl = L["t"][i] if i < nL else None
        ts = S["t"][j] if j < nS else None
        use_l = tl is not None and (ts is None or tl <= ts)
        tau = int(tl if use_l else ts)
        # (1) 시간이 칸 끝을 지났으면 닫는다
        if b_start is not None and tau >= b_start + P40:
            t_end = b_start + P40
            run, ok = finalize(bO, bC, run, t_end)
            b_start = None
            if ok:
                pend_sig, pend_bump, sig_t = t_end, False, t_end
        if use_l:
            o, c, wl = float(L["o"][i]), float(L["c"][i]), int(L["wall"][i])
            if clean0400 and wl == 240 and prevLC is not None:
                o = prevLC if tau - prevLT <= 480 * MIN else c
            bs = tau - (wl % 40) * MIN
            if b_start is None:
                b_start, bO = bs, o
            bC = c
            prevLC = c
            prevLT = tau
            i += 1
            if tau + P5 >= b_start + P40:
                t_end = b_start + P40
                run, ok = finalize(bO, bC, run, t_end)
                b_start = None
                if ok:
                    pend_sig, pend_bump, sig_t = t_end, False, t_end
        else:
            o, h, l, c = (float(S[x][j]) for x in ("o", "h", "l", "c"))
            ws = int(S["wall"][j])
            if clean0400 and ws == 240 and prevSC is not None:
                o = prevSC if tau - prevST <= 480 * MIN else c
                h, l = max(o, c), min(o, c)
            # (2) 기한 종가
            if in_pos and tau >= dlT:
                px = (o if tau == dlT else prevSC) * (1 - cost)
                cur.update(exit_t=dlT, exit_px=px, ret=px / ePx - 1, how="LOC")
                trades.append(cur)
                in_pos = False
                free_at = dlT
            # (3) 손절·목표
            if in_pos and tau > eT:
                stop, tgt = ePx * (1 - sl), ePx * (1 + tp)
                px = how = None
                if sl > 0 and l <= stop:
                    px, how = min(o, stop) * (1 - cost), "SL"
                elif tp > 0 and h >= tgt * (1 + max(0.0002, cost)):
                    px, how = max(o, tgt), "TP"
                if px is not None:
                    cur.update(exit_t=tau, exit_px=px, ret=px / ePx - 1, how=how)
                    trades.append(cur)
                    in_pos = False
                    free_at = tau + P5
            # (4) 매수
            if pend_sig is not None and tau >= pend_sig:
                if ws == 240 and not pend_bump:
                    pend_bump = True
                else:
                    if tau - pend_sig <= 15 * MIN and (not kst_only or is_kst(tau)) and not in_pos and tau >= free_at and tau >= start_t:
                        in_pos = True
                        eRaw, ePx, eT = o, o * (1 + cost), tau
                        dlT = deadline_of(tau, cap_n)
                        cur = dict(sig_t=pend_sig, entry_t=tau, entry_px=o)
                    pend_sig, pend_bump = None, False
            prevSC = c
            prevST = tau
            j += 1
    df = pd.DataFrame(trades)
    return df, (dict(cur, open=True) if in_pos else None)


def reference():
    """엔진 R1 사건(비용 0, main 세계) → 2026 창 순차(연구와 같은 함수)."""
    ev = pd.read_parquet(LS_RES / "cache" / "cost0_short_events_main.parquet")
    r = ev[(ev.rule == "R1") & ev.resolved].copy()
    r = r[pd.to_datetime(r.session_date) >= pd.Timestamp("2026-01-02")].sort_values("t_entry").reset_index(drop=True)
    take = E.sequential(r.t_entry.to_numpy(), r.t_exit.to_numpy(), r.ret.to_numpy())
    return r[take].reset_index(drop=True)


def summarize(df):
    if df is None or len(df) == 0:
        return {"n": 0}
    r = df["ret"].to_numpy()
    eq = np.cumprod(1 + r)
    return {"n": int(len(r)), "cum": float(eq[-1] - 1), "win": float((r > 0).mean()),
            "mdd": float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min())}


def kst(t):
    return pd.Timestamp(int(t), tz="UTC").tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M")


def main():
    E.set_era("live")
    E.set_cutoff(pd.Timestamp("2026-12-07 20:00", tz=ET))
    ref = reference()
    port, open_pos = simulate("24h")
    # 연구 원장은 기한이 자료 끝(12/7 20:00 ET) 안에서 끝난 거래만 담는다
    cut = pd.Timestamp("2026-12-07 20:00", tz=ET).value
    port = port[port.exit_t <= cut].reset_index(drop=True)
    m = ref.merge(port, left_on="t_entry", right_on="entry_t", how="outer", indicator="side", suffixes=("_ref", "_port"))
    both = m[m.side == "both"]
    ret_diff = (both.ret_ref - both.ret_port).abs()
    exit_same = (both.t_exit == np.where(both.how == "LOC", both.exit_t, both.exit_t + P5))
    mism = m[(m.side != "both")]
    out = {
        "reference_engine_R1_2026_cost0": summarize(ref.rename(columns={"ret": "ret"})),
        "port_24h": summarize(port),
        "match": {"ref_n": int(len(ref)), "port_n": int(len(port)), "both": int(len(both)),
                  "only_ref": int((m.side == "left_only").sum()), "only_port": int((m.side == "right_only").sum()),
                  "exit_time_same": int(exit_same.sum()), "max_abs_ret_diff": float(ret_diff.max()) if len(both) else None},
        "mismatches": [{"entry_kst": kst(x.t_entry if not pd.isna(x.t_entry) else x.entry_t), "side": x.side,
                        "ret_ref": None if pd.isna(x.ret_ref) else round(float(x.ret_ref), 5),
                        "ret_port": None if pd.isna(x.ret_port) else round(float(x.ret_port), 5)}
                       for x in mism.itertuples()][:40],
        "open_position_port": None if open_pos is None else {"entry_kst": kst(open_pos["entry_t"]), "entry_px": open_pos["entry_px"]},
    }
    sess = {}
    for s in ("24h", "ext", "reg"):
        df, _ = simulate(s)
        df = df[df.exit_t <= cut]
        sess[s] = summarize(df)
        for name, a, b in (("h2_7_1", "2026-07-01", None), ("q4_10_1", "2026-10-01", None)):
            st = pd.Timestamp(a, tz=ET).value
            sess[s][name] = summarize(df[df.entry_t >= st])
    out["by_session"] = sess
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()
