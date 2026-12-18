"""본 엔진 실행: 세 변형(u51_open, u51_10, core40_open)의 설정 수익·회전율·신호·종목 보유 수익을 results/engine/에 쓴다.
사용: py code/engine/run_engine.py   (작업 폴더 무관)"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402
import handcheck as HC  # noqa: E402


def sig_frame(sig, tickers, cal):
    ids = list(sig)
    nS, N = cal.n, len(tickers)
    data = np.stack([sig[k].reshape(-1) for k in ids], axis=1)      # (nS*N, nsig), 행 = (세션, 종목)
    mi = pd.MultiIndex.from_product([cal.dates, tickers], names=["decision_date", "ticker"])
    return pd.DataFrame(data, index=mi, columns=ids)


def stock_ret_frame(R, tickers, cal):
    idx = cal.dates.copy()
    idx.name = "entry_date"
    return pd.DataFrame(R, index=idx, columns=tickers)


def h_returns(op, h):
    out = np.full_like(op, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:-h] = op[h:] / op[:-h] - 1.0
    return out


def main():
    t0 = time.time()
    os.makedirs(E.OUT, exist_ok=True)
    cal = E.Calendar(E.load_sessions())
    U51 = sorted(E.universe())
    C40 = sorted(E.universe(core=True))
    allt = U51 + ["SOXX"]
    panel = E.Panel(cal, allt)
    j51 = panel.col(U51)
    j40 = panel.col(C40)
    jsx = panel.col(["SOXX"])[0]
    notes = {"interpretation": E.INTERPRETATION,
             "config_id_format": "<신호>|K<1,3,5>|<TOP,BOT>, 신호 = S0|na|W<w> 또는 S<1-9>|<15m,40m,60m,240m,1d>|W<w>",
             "extra_outputs": "n_held_<variant>.parquet = 설정별 그날 실제 보유 종목 수(0 = 현금·신호 없음)",
             "index_note": "config_returns·turnover·n_held·picks 지수 = 진입일 2026-05-05~12-17(158행). stock_ret_* 지수 = 160세션 전부(05-01~12-17).", "sessions": [str(cal.sessions[0]), str(cal.sessions[-1]), cal.n]}

    op = panel.open_price()
    p10 = panel.price_1000()
    c16 = panel.close_1600()
    R_open, _ = E.holding_returns(op, c16)
    R_10, _ = E.holding_returns(p10, c16)

    # 종목 보유 수익(51종목)
    stock_ret_frame(R_open[:, j51], U51, cal).to_parquet(os.path.join(E.OUT, "stock_ret_open.parquet"))
    stock_ret_frame(R_10[:, j51], U51, cal).to_parquet(os.path.join(E.OUT, "stock_ret_10.parquet"))
    for h in (3, 5):
        stock_ret_frame(h_returns(op, h)[:, j51], U51, cal).to_parquet(os.path.join(E.OUT, f"stock_ret_open_h{h}.parquet"))

    # 신호
    t1 = time.time()
    sig51 = E.compute_signals(cal, panel.close_ff[:, j51])
    sig40 = E.compute_signals(cal, panel.close_ff[:, j40])
    sig_frame(sig51, U51, cal).to_parquet(os.path.join(E.OUT, "signals_u51.parquet"))
    sig_frame(sig40, C40, cal).to_parquet(os.path.join(E.OUT, "signals_core40.parquet"))
    notes["runtime_signals_sec"] = round(time.time() - t1, 1)
    ord51 = E.rank_orders(sig51, U51)
    ord40 = E.rank_orders(sig40, C40)

    variants = {
        "u51_open": (ord51, op[:, j51], R_open[:, j51], U51, R_open[:, jsx]),
        "u51_10": (ord51, p10[:, j51], R_10[:, j51], U51, R_10[:, jsx]),
        "core40_open": (ord40, op[:, j40], R_open[:, j40], C40, R_open[:, jsx]),
    }
    notes["variants"] = {}
    for name, (orders, epx, R, tick, Rsx) in variants.items():
        t2 = time.time()
        fe = E.first_trade_entry(orders)
        ret, tov, nh, picks = E.run_configs(orders, epx, R, tick, cal, fe)
        sl = slice(fe, cal.n)
        ew, sx, cnt = E.ew_and_bench(R, Rsx, sl)
        ret["EW"] = ew
        ret["SOXX"] = sx
        assert np.isfinite(ret.to_numpy()).all(), name
        ret.to_parquet(os.path.join(E.OUT, f"config_returns_{name}.parquet"))
        tov.to_parquet(os.path.join(E.OUT, f"turnover_{name}.parquet"))
        nh.to_parquet(os.path.join(E.OUT, f"n_held_{name}.parquet"))
        if name == "u51_open":
            picks.to_parquet(os.path.join(E.OUT, "picks_u51_open.parquet"))
        sig = sig51 if name != "core40_open" else sig40
        e_mask = np.zeros(cal.n, bool)
        e_mask[sl] = True
        nonnan_by_sid = {sid: np.isfinite(a).sum(axis=1) for sid, a in sig.items()}
        dec = slice(fe - 1, cal.n - 1)
        # 신호 결측 수: 전체 칸 / 판정 구간(결정일 2026-06-30 이후 = 진입 07-01 이후) 칸
        d630 = cal.sidx[pd.Timestamp("2026-06-30").date()]
        allsig = np.stack([a for a in sig.values()])
        cfg_cols = [c for c in ret.columns if c not in ("EW", "SOXX")]
        nh_np = nh[cfg_cols].to_numpy()
        notes["variants"][name] = {
            "universe_n": len(tick),
            "first_entry": str(cal.sessions[fe]), "last_entry": str(cal.sessions[-1]), "rows": int(cal.n - fe),
            "n_configs": len(cfg_cols),
            "eligible_EW_count_per_day": {"min": int(cnt.min()), "median": float(np.median(cnt)), "max": int(cnt.max())},
            "eligible_EW_count_from_0701": {"min": int(cnt[cal.sidx[pd.Timestamp('2026-07-01').date()] - fe:].min())},
            "signal_nonnan_count_per_decision_day": {
                sid: {"min_from_0630": int(nonnan_by_sid[sid][d630:].min()),
                      "median_from_0630": float(np.median(nonnan_by_sid[sid][d630:]))}
                for sid in ["S0|na|W1", "S0|na|W20", "S2|60m|W20", "S3|1d|W3", "S3|15m|W3", "S4|1d|W20", "S8|1d|W3"]},
            "signal_nan_cells": {"total": int(np.isnan(allsig).sum()), "cells": int(allsig.size),
                                 "decision_from_0630": int(np.isnan(allsig[:, d630:]).sum()),
                                 "cells_from_0630": int(allsig[:, d630:].size)},
            "signals_all_nan_from_0630_days": {sid: int((nonnan_by_sid[sid][d630:] == 0).sum())
                                               for sid in sig if (nonnan_by_sid[sid][d630:] == 0).any()},
            "cash_days_from_0701": {"configs_with_any": int((nh_np[cal.sidx[pd.Timestamp('2026-07-01').date()] - fe:] == 0).any(axis=0).sum()),
                                    "max_days": int((nh_np[cal.sidx[pd.Timestamp('2026-07-01').date()] - fe:] == 0).sum(axis=0).max())},
            "EW_mean_daily": float(np.mean(ew)), "EW_cum": float(np.prod(1 + ew) - 1),
            "SOXX_mean_daily": float(np.mean(sx)), "SOXX_cum": float(np.prod(1 + sx) - 1),
            "SOXX_daily_min_max": [float(np.min(sx)), float(np.max(sx))],
            "runtime_sec": round(time.time() - t2, 1),
        }
        _ = dec, e_mask

    # 점검: 12-17 open→close
    last = pd.read_parquet(os.path.join(E.OUT, "stock_ret_open.parquet")).iloc[-1]
    notes["sanity_1217_open_to_close"] = {k: round(float(last[k]), 5) for k in ["ALAB", "CRDO", "GLW"]}
    notes["exit_missing_with_entry"] = {
        "open": int((np.isfinite(op[:-1, j51]) & ~np.isfinite(op[1:, j51])).sum()),
        "10:00": int((np.isfinite(p10[:-1, j51]) & ~np.isfinite(p10[1:, j51])).sum())}
    notes["not_buyable_stock_days"] = {
        "open": int((panel.has_sess[:, j51] & ~np.isfinite(op[:, j51])).sum()),
        "10:00": int((panel.has_sess[:, j51] & ~np.isfinite(p10[:, j51])).sum())}
    notes["missing_stock_sessions"] = {t: int((~panel.has_sess[:, j]).sum()) for t, j in zip(allt, range(len(allt)))
                                       if (~panel.has_sess[:, j]).any()}
    notes["handcheck"] = HC.run_checks(cal, sig51, U51, n_detail=3, n_extra=40, seed=20261218)
    notes["handcheck_core40"] = HC.run_checks(cal, sig40, C40, n_detail=0, n_extra=20, seed=40,
                                              sigfile="signals_core40.parquet")
    notes["handcheck_returns"] = HC.check_returns(cal, U51)
    notes["runtime_total_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(E.OUT, "engine_notes.json"), "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: notes[k] for k in ["sanity_1217_open_to_close", "runtime_total_sec"]}, ensure_ascii=False))
    print(json.dumps(notes["variants"], ensure_ascii=False, indent=1)[:4000])
    print("handcheck all ok:", notes["handcheck"]["all_ok"], notes["handcheck_core40"]["all_ok"],
          notes["handcheck_returns"]["all_ok"])


if __name__ == "__main__":
    main()
