"""정규장 종가 근사 점검(2026-12-07, 청산·비용·체결 감사). 엔진의 'at_close' 청산가 = 마지막 정규 5분봉(15:55 봉) 종가.
이를 yfinance 공식 종가와 비교한다. yfinance auto_adjust=False 의 Close = 분할만 반영(배당 미반영) 종가 — Alpaca adjustment=split 와 같은 기준.
(auto_adjust=True 는 배당까지 소급 조정해 과거 값이 배당률만큼 낮아지므로 비교에 쓰지 않고 참고로만 같이 잰다.)
결과: ../results/close_proxy_check.json
사용: py close_proxy_check.py
"""
import json

import numpy as np
import pandas as pd
import yfinance as yf

import engine as E


def main():
    out = {}
    days = E.calendar()[0]
    for sym in ("SOXS", "SQQQ", "SBIT"):
        d = E.daily(sym)
        px = pd.Series(d["close"].to_numpy(), index=pd.DatetimeIndex(days[d["sd"].to_numpy()]))
        # 대안: 종가 직후 첫 5분봉(16:00 애프터 봉) 시가 — 종가 단일가 체결이 16:00:00 이후 타임스탬프로 이 봉에 들어간다
        b = E.base5(sym)
        aft = np.flatnonzero(b["ph"] == E.AFTER)
        first = aft[np.r_[True, b["sd"][aft][1:] != b["sd"][aft][:-1]]]
        alt = pd.Series(b["o"][first], index=pd.DatetimeIndex(days[b["sd"][first]]))
        res = {}
        for adj in (False, True):
            y = yf.download(sym, start="2026-01-01", end="2026-12-05", interval="1d", auto_adjust=adj, progress=False)
            if isinstance(y.columns, pd.MultiIndex):
                y.columns = y.columns.get_level_values(0)
            yc = y["Close"]
            yc.index = pd.DatetimeIndex(yc.index).tz_localize(None)
            j = pd.concat([px, yc, alt], axis=1, join="inner").dropna()
            j.columns = ["proxy", "official", "after_open"]
            j = j[(j.index >= "2026-01-02") & (j.index <= "2026-12-04")]
            err = (j["proxy"] / j["official"] - 1)
            res["split_only" if not adj else "auto_adjust_true"] = {
                "days": int(len(err)), "median_signed": float(err.median()), "median_abs": float(err.abs().median()),
                "p90_abs": float(err.abs().quantile(.9)), "max_abs": float(err.abs().max()),
                "share_abs_gt_10bp": float((err.abs() > 0.001).mean()),
                "alt_1600_open_median_abs": float((j["after_open"] / j["official"] - 1).abs().median()),
                "alt_1600_open_share_abs_gt_10bp": float(((j["after_open"] / j["official"] - 1).abs() > 0.001).mean()),
                "worst_days": {str(k.date()): round(float(v), 5) for k, v in err.abs().sort_values().tail(3).items()}}
        out[sym] = res
        print(sym, json.dumps(res["split_only"], ensure_ascii=False))
    (E.RESULTS / "close_proxy_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
