"""py -B .../desk-seven-overnight-limit2-tp1/code/retest.py"""
from itertools import product

import numpy as np
import pandas as pd

from common import (Account, CANDS, END, OVERNIGHT, ROOT, SOURCE, SYMS, Tape, aggregate,
                    metrics, pct, promising, research, setup, write_json)
from core import base_arrays, metrics as original_metrics
from sim_on import sim_overnight

BASELINE = (0.02, 0.01, 2)
CONFIGS = list(product((0.015, 0.02, 0.025), (0.005, 0.01, 0.015), (1, 2, 3)))
FOLDER = CANDS / OVERNIGHT
RULE = "직전 정규장 종가 −2% 지정가, 정규장 매수. +1% 익절은 깨어 있을 때 활성화, 깨어 있는 프리장과 예약 정규장에서 체결. 미체결은 두 번째 후속 정규장 시가 청산."


def config(key):
    depth, target, hold = key
    return {"depth": depth, "target": target, "hold_sessions": hold}


def run(tape, key, start, stop, margin=0):
    depth, target, hold = key
    low_limit = np.vstack((np.full(len(SYMS), np.nan), tape.close[:-1] * (1 - depth)))
    account = Account(tape)
    lo, hi = np.searchsorted(tape.d, tape.bounds(start, stop))
    for j in range(lo, hi):
        day = tape.d[j]
        held = account.symbol
        if held >= 0:
            armed = armed or tape.awake[j]
            if tape.first[j] and day >= entry_day + hold:
                account.sell(j, tape.o[j, held], "시간 정리")
            elif armed and (tape.reg[j] or tape.awake[j]) and tape.h[j, held] >= target_px * (1 + margin):
                account.sell(j, max(tape.o[j, held], target_px), "익절 지정가")
        elif tape.reg[j]:
            prices = low_limit[day]
            touches = np.flatnonzero(tape.l[j] <= prices * (1 - margin))
            if touches.size:
                # 시가에서 이미 가격 조건이 맞은 주문을 먼저, 같은 순서는 종목명 순.
                at_open = touches[tape.o[j, touches] <= prices[touches] * (1 - margin)]
                symbol = int(at_open[0] if at_open.size else touches[0])
                px = min(tape.o[j, symbol], prices[symbol])
                account.buy(j, symbol, px, "전일 종가 지정가")
                entry_day, target_px, armed = day, px * (1 + target), tape.awake[j]
        account.mark(j)
    return account


def published(path, strict=False):
    frame = pd.read_parquet(path)
    mask = ((frame.entry == "종가-2%") & (frame["filter"] == "없음")
            & (frame.tgt == 0.01) & (frame.hold == 2) & frame.win.isin(["long", "short"]))
    if strict:
        mask &= ~frame.pre_buy & ~frame.pre_exit
    return {row.win: {"cum": row.all_ret, "mdd": row.all_mdd, "win": row.win_rate,
                      "mean": row.avg_trade, "trades_per_day": row.trades_per_day,
                      **({"trades": int(row.trades)} if not strict else {})}
            for row in frame.loc[mask].itertuples()}


def original_account(frames, schedule, halfs, start, step):
    """원 연구의 동일 비중 독립 계좌·동일 봉 우선순위를 SIP 자료에 재적용한다."""
    full_schedule = schedule.loc[:"2026-09-25"]
    nav, n, wins, sumret = [], 0, 0, 0
    for frame in frames.values():
        bars = aggregate(frame.loc[:"2026-09-25"], full_schedule, step, post=True)
        b = base_arrays(bars, halfs)
        idx = b["day_idx"]
        rth = b["is_reg"]
        close = pd.Series(b["c"][b["is_end"]], index=idx[b["is_end"]])
        prices = (close.shift(1) * 0.98).reindex(range(len(b["days"]))).to_numpy()
        first = np.zeros(len(bars), dtype=bool)
        first[np.flatnonzero(rth)[np.r_[True, np.diff(idx[rth]) != 0]]] = True
        pre = np.asarray(bars.index.hour * 60 + bars.index.minute < 570)
        j0 = int(np.searchsorted(b["dates"], pd.Timestamp(start).date()))
        eq, count, won, ret = sim_overnight.py_func(
            b["o"], b["h"], b["l"], b["c"], rth, pre, b["is_awake"], b["is_end"],
            first, idx, j0, prices, 0.01, 2, 0.0, 0.0, 0.0,
            np.full(len(prices), np.nan), 0.005, 0.03)
        nav.append(eq)
        n, wins, sumret = n + count, wins + won, sumret + ret
    m = original_metrics(np.mean(nav, axis=0))
    return {"cum": m["ret"], "mdd": m["mdd"], "trades": n, "win": wins / n, "mean": sumret / n}


def main():
    zero = SOURCE / "results/run_on_zero.parquet"
    strict = SOURCE / "results/run_on2_strict.parquet"
    frames, schedule, halfs, inputs = setup(OVERNIGHT, [zero, strict])
    tape = Tape({symbol: aggregate(frame, schedule) for symbol, frame in frames.items()}, schedule)
    result = research(lambda key, start, stop: run(tape, key, start, stop), BASELINE, CONFIGS, config)
    result.update(
        id=OVERNIGHT, source_folder=SOURCE.relative_to(ROOT).as_posix(),
        rule=RULE,
        data_inputs=inputs, tradingview_ready=True,
        implementable_kst="개장 전 08~24시 KST에 매수 지정가를 건다. 깨어 있을 때 매수 확인 직후 또는 다음 프리장부터 매도 지정가를 걸고 둘째 후속 개장(22:30/23:30 KST)에 시간 정리가 가능하다. 모의의 7종목 첫 체결을 자는 동안 한 자리로 보장하려면 종목 간 첫 체결 취소나 같은 제어가 필요하며, 증권사 지원은 확인되지 않았다.",
        notes=[
            "원 엔진의 매수봉 익절 금지와 갭 가격 개선을 유지했다. 한 자리에서 청산한 봉의 새 진입은 순서를 알 수 없어 다음 봉부터 허용했다. 동시에 조건이 맞으면 시가 도달이 먼저이며 같은 순서는 종목명 순이다.",
            "정규장 마지막 5분 봉 종가로 일말 평가한다. 월·분기 누적은 청산일 기준이므로 경계 보유분은 청산한 달에 잡힌다. 미청산 포지션은 거래 수익에는 빼고 일말 평가에는 포함했다.",
            "고정 전방은 9월 30일 이전에 청산한 거래로 고르고, 10월 1일부터 현금으로 별도 시작했다. 이동 전방도 확인월 첫날 현금으로 시작하고 시가 평가와 청산 수익을 함께 기록했다.",
            "원 보고서는 yfinance의 60분·5분, 종목당 독립 자금 1/7을 썼다. 이번 본값은 SIP 1분을 프리·정규장 5분으로 묶어 12월 10일까지 재시험했다. 같은 원 기간·규칙·회계의 SIP 대조를 별도 기록했다. SNDK는 2026-10-29 8대 1 분할을 반영해 다시 받은 alp1m_fill2026을 10월 28일까지 사용했다.",
            "7종목은 원 연구에서 9월 말 모멘텀으로 골랐다. 7~9월 수치에는 종목 선정 시점이 뒤에 오는 편향이 있다.",
        ],
        original_comparison={"published_zero": published(zero), "published_strict": published(strict, True),
                             "sip_long_60m": original_account(frames, schedule, halfs, "2026-01-02", 60),
                             "sip_short_5m": original_account(frames, schedule, halfs, "2026-07-16", 5)},
        strict_fill_sensitivity=metrics(run(tape, BASELINE, MAIN, END, margin=0.001)),
    )
    result["promising"] = promising(result)
    write_json(FOLDER / "results/result.json", result)
    print(OVERNIGHT, result["baseline_rule_metrics"]["trades"], pct(result["baseline_rule_metrics"]["cum"]))


if __name__ == "__main__":
    main()
