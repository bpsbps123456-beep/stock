"""'오늘도 먹혔나' 확인(2026-12-08 사용자 요청): 연구 캐시(~2026-12-04 20:00 ET) 뒤의 최신 24시간 5분봉을 따로 받아
고정 규칙(bear25.frozen_rules: 본안 U3·U4, J1, R1 등)의 신호·체결·현재 상태를 본다. 연구 캐시와 결과는 바꾸지 않는다.

- 최신 봉: Alpaca SIP·BOATS 5분봉(무료 키는 15분 지연), 2026-11-30 ~ 지금−16분 → cache/*_5Min_live.parquet(Git 제외)
- 진입·청산 정의는 engine 그대로. 아직 청산 기한 전이면 손절·목표 도달 여부를 지금까지의 봉으로 보고, 안 닿았으면 마지막 봉 종가로 평가(미실현).
- 겹치지 않는 순차(한 번에 한 포지션)를 연구 캐시 끝(12/4 20:00 ET) 뒤 신호부터 새로 적용한다.
결과: ../live/<KST 날짜>.json
사용: py live_check.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys

import numpy as np
import pandas as pd

import bear25 as B
import engine as E
import fetch as F
import gates as G
import h2_gates as H
import scan as S
from fetch_alpaca import Pace, keys

OUT = E.ROOT / "live"
SINCE = pd.Timestamp("2026-12-04 20:00", tz=E.ET)          # 연구 캐시 끝 = 확인 시작
FOCUS = ("R1", "U3_C0_kst", "U4_C0_kst", "U3_C0", "U4_C0", "U3_C1", "U4_C1", "J1", "DGreen4b_KN")


def fetch_live():
    now = pd.Timestamp.now(tz="UTC")
    end = (now - pd.Timedelta(minutes=16)).floor("5min").tz_convert(E.ET)
    F.START = pd.Timestamp("2026-11-30 00:00", tz=E.ET)
    F.CUTOFF = end + pd.Timedelta(minutes=5)
    headers, pace = keys(), Pace(3.0)
    F.download(F.URL, F.SYMBOLS, "sip", headers, pace, "sip_5Min_live")
    F.download(F.URL, F.SYMBOLS, "boats", headers, pace, "boats_5Min_live")
    # 23시간 거래 뒤 같은 5분봉이 SIP(거래소 야간)·BOATS 둘 다 있으면 SIP 를 쓴다(거래량이 훨씬 크다)
    sip = pd.read_parquet(E.CACHE / "sip_5Min_live.parquet")
    boats = pd.read_parquet(E.CACHE / "boats_5Min_live.parquet")
    key = set(zip(sip.symbol, sip.start))
    boats[[k not in key for k in zip(boats.symbol, boats.start)]].to_parquet(E.CACHE / "boats_5Min_live.parquet")
    return end + pd.Timedelta(minutes=5)


def open_status(c, ev_row, ex):
    """기한 전 포지션: 진입 다음 봉부터 지금까지 손절·목표(엔진과 같은 판정), 아니면 마지막 봉 종가로 미실현."""
    spec = E.EXITS[E.EXIT_NAMES.index(c["exit"])]
    j0, paid = int(ev_row.ej), float(ev_row.epx)
    stop = paid * (1 - spec["sl"]) if spec["sl"] > 0 else -1.0
    tgt = paid * (1 + spec["tp"]) if spec["tp"] > 0 else np.inf
    for j in range(j0 + 1, len(ex["t"])):
        if stop > 0 and ex["l"][j] <= stop:
            return "손절", min(ex["o"][j], stop) * (1 - ex["hs"][j]) / paid - 1, int(ex["t"][j])
        if tgt < np.inf and ex["h"][j] >= tgt * (1 + max(0.0002, ex["hs"][j])):
            return "목표", max(ex["o"][j], tgt) / paid - 1, int(ex["t"][j])
    jl = len(ex["t"]) - 1
    return "보유 중(미실현)", ex["c"][jl] * (1 - ex["hs"][jl]) / paid - 1, int(ex["t"][jl])


def kst(ns):
    return pd.Timestamp(int(ns), tz="UTC").tz_convert("Asia/Seoul").strftime("%m-%d %a %H:%M")


def et(ns):
    return pd.Timestamp(int(ns), tz="UTC").tz_convert(E.ET).strftime("%m-%d %a %H:%M")


def check(c, end_ns):
    base = H.base_of(c)
    ev, R, XT = S.load(base)
    s = E.EXIT_NAMES.index(c["exit"])
    m = (ev.k.to_numpy() == int(c["k"])) & H.mask_of(c, ev) & (ev.t_sig.to_numpy() > SINCE.value)
    sub, r, xt = ev[m].reset_index(drop=True), R[m, s], XT[m, s]
    ex = E.exec_arrays(E.PAIRS[c["pair"]][1])
    trades, free_at = [], -1
    for i in range(len(sub)):
        row = sub.iloc[i]
        if row.t_entry < free_at:
            continue
        if not np.isnan(r[i]) and xt[i] > 0:
            how, ret, t_out = "청산", float(r[i]), int(xt[i])
        else:
            how, ret, t_out = open_status(c, row, ex)
        trades.append(dict(signal_kst=kst(row.t_sig), entry_kst=kst(row.t_entry), entry_et=et(row.t_entry),
                           phase=E.PHASES[int(row.ph_entry)], entry_px=round(float(row.epx), 4), status=how,
                           ret_pct=round(ret * 100, 2), exit_or_mark_kst=kst(t_out)))
        free_at = t_out if how != "보유 중(미실현)" else end_ns + 1
    return trades


def main(skip_fetch=False):
    end = pd.Timestamp(E.CUTOFF_NS, tz="UTC") if skip_fetch else fetch_live()
    E.set_era("live")
    E.set_cutoff(end)
    G.set_offset(0)
    d = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXX"].dropna()
    ema20 = E.ema(d.to_numpy(float), 20)
    ctx = dict(data_end_et=end.tz_convert(E.ET).strftime("%Y-%m-%d %H:%M"),
               soxx_last_close=f"{d.index[-1]} {d.iloc[-1]:.2f}", soxx_ema20=round(float(ema20[-1]), 2),
               r1_premise_on=bool(d.iloc[-1] < ema20[-1]))
    res = {"context": ctx, "rules": {}}
    rules = {r["name"]: r for r in B.frozen_rules()}
    for name in FOCUS:
        res["rules"][name] = check(rules[name], end.value)
    for sym in ("SOXL", "SOXS", "SOXX"):
        b = E.base5(sym)
        k = b["t"] > SINCE.value
        if k.any():
            res["context"][f"{sym}_since_fri_close"] = f"{b['o'][k][0]:.2f} → {b['c'][k][-1]:.2f} ({(b['c'][k][-1] / b['o'][k][0] - 1) * 100:+.1f}%)"
    OUT.mkdir(exist_ok=True)
    day = pd.Timestamp.now(tz="Asia/Seoul").strftime("%Y-%m-%d")
    json.dump(res, open(OUT / f"{day}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main("--skip-fetch" in sys.argv)
