"""py -B .../desk-seven-kalman-240m/code/retest.py"""
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "desk-seven-overnight-limit2-tp1/code"))
from common import (Account, CANDS, KALMAN, MAIN, ROOT, SOURCE, SYMS, Tape, aggregate,
                    pct, promising, research, setup, write_json)
from core import base_arrays, map_completed, simulate, tf_bars
from evalcfg import indicator
from grid_short import window_metrics

BASELINE = (21, 50, 0.75, 1.75)
CONFIGS = list(product((17, 21, 25), (40, 50, 60), (0.65, 0.75, 0.85), (1.5, 1.75, 2.0)))
FOLDER = CANDS / KALMAN
RULE = "미국 정규장 240분, 칼만 Process Noise 0.02727(평활 21)·Measurement Noise 3.0·잔차 RMS 50·a 0.75·b 1.75. 매수·패닉 매수, 평범 보유, 매도 구간 청산. 패닉 매수는 평범 회복까지 매도 구간에서도 보유. 원형 과매수 절반 익절을 한 자리에서는 전량 익절."


def config(key):
    length, rms, a, b = key
    return {"smooth": length, "rms": rms, "a": a, "b": b}


def study_inputs(bars, opens, key):
    length, rms, a, b = key
    zs, ps, ts = [], [], []
    for frame in bars.values():
        center, width, zone = indicator(frame, length, "rms", rms, a, b)
        ix = map_completed(opens, frame.end_ns.to_numpy())
        valid = ix >= 0
        zs.append(np.where(valid, zone[ix], -9))
        ps.append(np.where(valid, center[ix] - b * width[ix], np.nan))
        ts.append(np.where(valid, center[ix] + b * width[ix], np.nan))
    return np.asarray(zs).T, np.asarray(ps).T, np.asarray(ts).T


def run(tape, opens, closes, signal, start, stop):
    zones, panic_px, target_px = signal
    account = Account(tape)
    first, last = tape.bounds(start, stop)
    panic_entry = False
    for day in range(first, last):
        op, cl = opens[day], closes[day]
        z = zones[day]
        held = account.symbol
        skip_open = False
        exclude = -1
        if held >= 0:
            if z[held] >= 0:
                panic_entry = False
            overbought = z[held] == 2 and zones[day - 1, held] != 2
            if overbought or (z[held] == -1 and not panic_entry):
                account.sell(op, tape.o[op, held], "과매수 시가" if overbought else "매도 구간 시가")
                skip_open = True
        else:
            market = np.flatnonzero((z == 1) | (z == -2))
            if market.size:
                symbol = int(market[0])
                panic_entry = z[symbol] == -2
                account.buy(op, symbol, tape.o[op, symbol], "패닉 구간 시가" if panic_entry else "매수 구간 시가")

        after = op + int(skip_open)
        held = account.symbol
        if held >= 0:
            tp = target_px[day, held]
            reaches = np.flatnonzero(tape.h[op:cl + 1, held] >= tp)
            if reaches.size:
                exit_bar = op + int(reaches[0])
                account.sell(exit_bar, max(tape.o[exit_bar, held], tp), "과매수 지정가")
                after, exclude = exit_bar + 1, held

        if account.symbol < 0 and after <= cl:
            limit = panic_px[day]
            touches = tape.l[after:cl + 1] <= limit
            if exclude >= 0:
                touches[:, exclude] = False  # 익절 전에는 그 종목의 패닉 매수 지정가를 걸지 않았다.
            active = np.flatnonzero(touches.any(axis=1))
            if active.size:
                at = int(active[0])
                buy_bar = after + at
                candidates = np.flatnonzero(touches[at])
                at_open = candidates[tape.o[buy_bar, candidates] <= limit[candidates]]
                symbol = int(at_open[0] if at_open.size else candidates[0])
                account.buy(buy_bar, symbol, min(tape.o[buy_bar, symbol], limit[symbol]), "패닉 지정가")
                panic_entry = True  # 시가 매수와 달리, 이 경우 해당 세션의 익절 지정가는 미리 활성화되지 않는다.
        account.mark(cl)
    return account


def published(path):
    d = pd.read_parquet(path)
    row = d[(d.tf == 240) & (d.eth == False) & (d.L == 21) & (d.norm == "rms") & (d.n == 50)
            & (d.a == 0.75) & (d.b == 1.75) & (d.tp_half == True) & (d.panic_hold == True)].iloc[0]
    return {**{k: float(row[k]) for k in ("all_ret", "all_mdd", "val_ret", "val_mdd")},
            "fills": int(row.trades)}


def original_account(frames, schedule, halfs, bands, start, split, step, cost=0.0005, half=True,
                     end="2026-09-25"):
    """요약의 절반 익절·종목별 독립 계좌를 원 코드로 계산한다."""
    nav, fills = [], 0
    for symbol, minute in frames.items():
        bars = aggregate(minute.loc[:end], schedule.loc[:end], step, post=True)
        b = base_arrays(bars, halfs)
        tb = bands[symbol]
        center, width, zone = indicator(tb, 21, "rms", 50, 0.75, 1.75)
        complete = map_completed(b["start_ns"], tb.end_ns.to_numpy())
        j0 = int(np.searchsorted(b["dates"], pd.Timestamp(start).date()))
        eq, n, _, _ = simulate.py_func(b["o"], b["h"], b["l"], b["c"], b["is_reg"], b["is_awake"], b["is_end"],
                                      complete, zone, center + 1.75 * width, center - 1.75 * width,
                                      j0, half, True, True, cost, False)
        nav.append(eq)
        fills += n
    days = schedule.loc[start:end].index
    return {**window_metrics(np.mean(nav, axis=0), days < split), "fills": fills}


def main():
    long = SOURCE / "results/grid_long2.parquet"
    short = SOURCE / "results/grid_short2.parquet"
    frames, schedule, halfs, inputs = setup(KALMAN, [long, short])
    base = {symbol: aggregate(frame, schedule) for symbol, frame in frames.items()}
    tape = Tape(base, schedule)
    opens, closes = np.flatnonzero(tape.first), np.flatnonzero(tape.last)
    bands = {symbol: tf_bars(frame, 240, False, halfs) for symbol, frame in base.items()}
    open_time = tape.index[opens].as_unit("ns").asi8
    signals = {key: study_inputs(bands, open_time, key) for key in CONFIGS}
    result = research(lambda key, start, stop: run(tape, opens, closes, signals[key], start, stop),
                      BASELINE, CONFIGS, config)
    result.update(
        id=KALMAN, source_folder=SOURCE.relative_to(ROOT).as_posix(),
        rule=RULE,
        data_inputs=inputs, tradingview_ready=True,
        implementable_kst="완성된 전 세션 정규장 240분봉을 08~24시 KST에 확인하고 22:30/23:30 KST 개장에 시가 주문을 낼 수 있다. 예약 지정가는 개장 전에 설정한다. 한 자리 모의의 종목 간 첫 체결 취소와 시가 매수 직후 자동 익절 활성화는 증권사 지원이 확인되지 않았다.",
        notes=[
            "원형의 구간·패닉 보유·예약 지정가 판단은 그대로 사용했다. 단계 2 한 자리에서는 과매수 절반 매도를 전량 매도로 바꿨다. SIP 1분을 정규장 240분 신호와 5분 체결봉으로 집계했다.",
            "매매 결정에 직전 정규장에서 완성된 240분봉만 사용했다. 240분 정규장 봉들은 KST 00~08시에 닫혀 판단일 개장 후에 새 신호가 없다. 체결 우선순위는 시가 구간 주문, 시가에서 이미 도달한 패닉 주문, 같은 순서의 종목명 순이다.",
            "청산 봉과 같은 봉의 재진입을 건너뛰고 익절 전 보유한 종목의 패닉 지정가는 그 세션 동안 재활성화하지 않았다. 보유 중 지나간 다른 종목의 시가 신호는 이월하지 않았다.",
            "월·분기는 청산일 기준이다. 미청산 거래를 거래 수익에서 빼고 마지막 정규장 종가 평가에는 반영했다. 고정 및 이동 전방의 확인 구간은 현금으로 별도 시작했다.",
            "7월부터 시작한 기준 규칙이 12회여서 프로토콜에 따라 2026년 전체도 주 집계로 냈다. 요청한 7월 이후의 별도 시작 수치와 격자는 jul_dec_retest에 있으며, 전방 선택과 계열 판정에는 7월 이후 집계를 썼다.",
            "원 연구는 yfinance·7종목 균등한 독립 자금·시가 편도 0.05%·과매수 절반 익절이다. 같은 기간과 회계의 SIP 대조와 7월 이후 SIP 회계 변경 대조를 기록했다. 종목은 9월 말 모멘텀으로 정해 7~9월 숫자에 종목 선정 시점 편향이 있다. SNDK는 2026-10-29 8대 1 분할 반영 SIP를 사용했고 2025년 10월 예열 가격은 8로 나눴다.",
        ],
        original_comparison={
            "published_long_60m": published(long), "published_short_5m": published(short),
            "sip_long_60m": original_account(frames, schedule, halfs, bands, "2026-01-02", "2026-06-01", 60),
            "sip_short_5m": original_account(frames, schedule, halfs, bands, "2026-07-16", "2026-08-20", 5),
            "sip_main_half": original_account(frames, schedule, halfs, bands, MAIN, "2026-10-01", 5,
                                             cost=0, end="2026-12-10"),
            "sip_main_full_exit": original_account(frames, schedule, halfs, bands, MAIN, "2026-10-01", 5,
                                                  cost=0, half=False, end="2026-12-10"),
        },
    )
    result["promising"] = promising(result)
    write_json(FOLDER / "results/result.json", result)
    print(KALMAN, result["baseline_rule_metrics"]["trades"], pct(result["baseline_rule_metrics"]["cum"]))


if __name__ == "__main__":
    main()
