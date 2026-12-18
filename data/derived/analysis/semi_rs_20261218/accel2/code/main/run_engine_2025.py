"""3세대(accel2) 2025 엔진 실행 — 1세대 엔진(../../../code/engine/engine.py)을 고치지 않고 모듈 전역만 바꿔 2025 캐시에 돌린다.

바꾸는 전역: CACHE(→ cache/sip5m_2025), EARLY_CLOSE_SLOTS(2025-07-03·11-28·12-24 13:00 → 42칸), OUT(→ accel2/results/main).
CBRS는 2025 캐시에 없어(상장 전) 유니버스에서 빠진다. 엔진에서 자료 없는 종목은 B·신호·순위·EW에서 모두 빠지므로
'모두 결측인 열'로 넣은 것과 같은 결과다.
출력(accel2/results/main/):
  config_returns_2025_u51_open.parquet (1494 설정 + EW + SOXX), n_held_2025_u51_open.parquet, turnover_2025_u51_open.parquet,
  picks_2025_u51_open_S2W2.parquet (S2 W2 TOP 12개), stock_ret_open_2025.parquet, close16_2025.parquet,
  close16_2026.parquet(2026 엔진 그대로, 베타용), engine2025_notes.json
사용: py run_engine_2025.py  (작업 폴더 무관, 결정적)
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(os.path.dirname(HERE))
F = os.path.dirname(A)
sys.path.insert(0, os.path.join(F, "code", "engine"))
sys.path.insert(0, os.path.join(F, "code"))
import engine as E  # noqa: E402

OUT = os.path.join(A, "results", "main")
CACHE25 = os.path.join(F, "cache", "sip5m_2025")
EARLY25 = {date(2025, 7, 3): 42, date(2025, 11, 28): 42, date(2025, 12, 24): 42}
S2W2 = [f"S2|{b}|W2|K{k}|TOP" for b in ("15m", "40m", "60m", "240m") for k in (1, 3, 5)]


def early_close_check(cache):
    """SPY 정규장 5분봉 거래량으로 조기 폐장일을 찾는다: 15:55 봉 거래량 ÷ 09:30~12:55 봉 평균 거래량."""
    s = pd.read_parquet(os.path.join(cache, "SPY.parquet"))
    mm = s.index.hour * 60 + s.index.minute
    reg = s[(mm >= 570) & (mm < 960)]
    mm = reg.index.hour * 60 + reg.index.minute
    mor = reg[mm < 780].groupby(reg[mm < 780].index.date)["Volume"].mean()
    aft = reg[mm >= 785].groupby(reg[mm >= 785].index.date)["Volume"].mean()
    last = reg[mm == 955].groupby(reg[mm == 955].index.date)["Volume"].sum().reindex(mor.index).fillna(0.0)
    r_last = (last / mor).sort_values()
    r_aft = (aft / mor).reindex(mor.index).sort_values()
    flagged = sorted(d for d, v in r_last.items() if v < 0.2)
    return {"rule": "15:55 봉 거래량 / 09:30~12:55 봉 평균 거래량 < 0.2 이면 조기 폐장",
            "flagged": [str(d) for d in flagged],
            "lowest5_1555_ratio": {str(d): round(float(v), 4) for d, v in r_last.head(5).items()},
            "lowest5_1305_1555_mean_ratio": {str(d): round(float(v), 4) for d, v in r_aft.head(5).items()},
            "matches_assumed": flagged == sorted(EARLY25)}


def close16_2026():
    """2026 엔진(원래 전역)의 16:00 종가 — 베타 계산용. 엔진 지수와 같은 160세션."""
    cal = E.Calendar(E.load_sessions())
    U = sorted(E.universe())
    p = E.Panel(cal, U)
    return pd.DataFrame(p.close_1600(), index=cal.dates, columns=U)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    notes = {"engine_file": os.path.relpath(E.__file__, F), "overrides": {}}

    # 2026 종가(원래 전역 그대로)
    assert E.CACHE == os.path.join(F, "cache", "sip5m")
    c26 = close16_2026()
    c26.index.name = "session"
    c26.to_parquet(os.path.join(OUT, "close16_2026.parquet"))

    # 전역 교체
    E.CACHE = CACHE25
    E.EARLY_CLOSE_SLOTS = dict(EARLY25)
    E.OUT = OUT
    notes["overrides"] = {"CACHE": os.path.relpath(CACHE25, F), "EARLY_CLOSE_SLOTS": {str(k): v for k, v in EARLY25.items()},
                          "OUT": os.path.relpath(OUT, F)}
    notes["early_close_check"] = early_close_check(CACHE25)
    if not notes["early_close_check"]["matches_assumed"]:
        raise SystemExit(f"조기 폐장 가정 불일치: {notes['early_close_check']}")

    cal = E.Calendar(E.load_sessions())
    U_all = sorted(E.universe())
    U = [t for t in U_all if os.path.exists(os.path.join(CACHE25, f"{t}.parquet"))]
    notes["universe_missing_2025"] = sorted(set(U_all) - set(U))
    notes["universe_n_used"] = len(U)
    allt = U + ["SOXX"]
    panel = E.Panel(cal, allt)
    jU = panel.col(U)
    jsx = panel.col(["SOXX"])[0]
    op = panel.open_price()
    c16 = panel.close_1600()
    R_open, _ = E.holding_returns(op, c16)

    idx = cal.dates.copy()
    idx.name = "entry_date"
    pd.DataFrame(R_open[:, jU], index=idx, columns=U).to_parquet(os.path.join(OUT, "stock_ret_open_2025.parquet"))
    cdf = pd.DataFrame(c16[:, jU], index=cal.dates, columns=U)
    cdf.index.name = "session"
    cdf.to_parquet(os.path.join(OUT, "close16_2025.parquet"))

    t1 = time.time()
    sig = E.compute_signals(cal, panel.close_ff[:, jU])
    notes["runtime_signals_sec"] = round(time.time() - t1, 1)
    orders = E.rank_orders(sig, U)
    fe = E.first_trade_entry(orders)
    ret, tov, nh, picks = E.run_configs(orders, op[:, jU], R_open[:, jU], U, cal, fe)
    sl = slice(fe, cal.n)
    ew, sx, cnt = E.ew_and_bench(R_open[:, jU], R_open[:, jsx], sl)
    ret["EW"] = ew
    ret["SOXX"] = sx
    assert np.isfinite(ret.to_numpy()).all()
    ret.to_parquet(os.path.join(OUT, "config_returns_2025_u51_open.parquet"))
    tov.to_parquet(os.path.join(OUT, "turnover_2025_u51_open.parquet"))
    nh.to_parquet(os.path.join(OUT, "n_held_2025_u51_open.parquet"))
    picks[S2W2].to_parquet(os.path.join(OUT, "picks_2025_u51_open_S2W2.parquet"))

    cfg_cols = [c for c in ret.columns if c not in ("EW", "SOXX")]
    first_live = {c: str(nh.index[np.argmax(nh[c].to_numpy() > 0)].date()) for c in S2W2}
    notes.update({
        "sessions": [str(cal.sessions[0]), str(cal.sessions[-1]), cal.n],
        "first_entry": str(cal.sessions[fe]), "last_entry": str(cal.sessions[-1]), "rows": int(cal.n - fe),
        "n_configs": len(cfg_cols),
        "S2W2_first_held_entry": first_live,
        "eligible_EW_count_per_day": {"min": int(cnt.min()), "median": float(np.median(cnt)), "max": int(cnt.max())},
        "EW_cum": float(np.prod(1 + ew) - 1), "SOXX_cum": float(np.prod(1 + sx) - 1),
        "missing_stock_sessions": {t: int((~panel.has_sess[:, j]).sum()) for t, j in zip(allt, range(len(allt)))
                                   if (~panel.has_sess[:, j]).any()},
        "not_buyable_stock_days_open": int((panel.has_sess[:, jU] & ~np.isfinite(op[:, jU])).sum()),
        "early_close_bar_counts": {str(d): {b: int(cal.bar_end[b][cal.sidx[d]] - cal.bar_start[b][cal.sidx[d]]) for b in E.BARS}
                                   for d in EARLY25},
        "last_day_note": "마지막 진입일(2025-12-31) 보유분은 2026-01-02 시가가 캐시에 없어 12-31 16:00 종가에 판 값(엔진 규칙).",
        "runtime_total_sec": round(time.time() - t0, 1),
    })
    with open(os.path.join(OUT, "engine2025_notes.json"), "w", encoding="utf-8") as fh:
        json.dump(notes, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: notes[k] for k in ("sessions", "first_entry", "rows", "n_configs", "universe_missing_2025",
                                             "early_close_check", "S2W2_first_held_entry", "EW_cum", "SOXX_cum",
                                             "missing_stock_sessions", "runtime_total_sec")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
