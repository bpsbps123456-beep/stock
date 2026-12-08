"""트레이딩뷰 서버 대조용 Pine(cwh_tv_batch.pine)을 만든다.

원본 지표(cup_with_handle_20261202/tradingview_cwh.pine)의 cupFits·findBreakout을 글자 그대로 복사하고,
매수·매도 상태기계는 원본 108~160행과 같은 순서·조건으로 simStats 함수에 옮긴다.
한 번 호출에 종목 4개 × (정규장 / 확장거래 / 확장거래 + 한국시간 자정 전 진입) 3변형을 request.security로 계산한다.

계산 창: calcFrom(2026-05-01) 전에는 돌파를 찾지 않는다. 보유는 최대 35봉이라 7월 1일 이후 거래는 전체 이력 계산과 같다
(MU로 확인: 전체 이력 계산값과 소수점까지 비교). calcTo(2026-12-07 16:00 ET)부터는 상태를 얼린다 — 실행 시각과 관계없이
같은 값을 얻기 위해서다.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[1] / "cup_with_handle_20261202" / "tradingview_cwh.pine"
OUT = HERE / "cwh_tv_batch.pine"
N_SYMBOLS = 4

src = ORIGINAL.read_text(encoding="utf-8")
funcs = src[src.index("cupFits(int leftAgo"):src.index("bool barHasPrices")].rstrip() + "\n"

header = '''//@version=6
// 2026-12-08 트레이딩뷰 서버 대조용(code/make_tv_batch.py가 만든다). cupFits·findBreakout은 원본 글자 그대로.
indicator("CWH 60 batch", overlay = true, max_bars_back = 64)

string cupMode = input.string("국지 고점 (ANT)", "컵의 왼쪽 고점", options = ["국지 고점 (ANT)", "30봉 최고점"])
float takeProfitR = input.float(1.0, "익절 목표 (R)", options = [1.0, 1.5])
int statStart = input.time(timestamp("2026-07-01T00:00:00-04:00"), "집계 시작(진입 시각)")
int calcFrom = input.time(timestamp("2026-05-01T00:00:00-04:00"), "계산 시작")
int calcTo = input.time(timestamp("2026-12-07T16:00:00-05:00"), "계산 끝(이 시각부터 얼림)")
'''
header += "".join(f'string sym{i} = input.string("", "종목 {i}")\n' for i in range(1, N_SYMBOLS + 1))
header += '''bool strictCup = cupMode == "30봉 최고점"

const string SEOUL = "Asia/Seoul"
const int HOLD_BARS = 35
const int EXIT_STOP = 1
const int EXIT_TARGET = 2
const int EXIT_TIME = 3

'''

sim = '''
// 원본 전역 상태기계(108~160행)와 같은 순서·조건. active 밖에서는 상태를 바꾸지 않는다.
simStats(bool manualOnly, bool strict, float tpR, int startAt, int fromAt, int toAt) =>
    bool barHasPrices = not na(open) and not na(high) and not na(low) and not na(close)
    int barsSinceMissing = ta.barssince(not barHasPrices)
    bool haveHistory = bar_index >= 33 and (na(barsSinceMissing) or barsSinceMissing > 37)
    int prevTradingDay = time_tradingday[1]
    var float queuedStop = na
    var float openEntry = na
    var float openStop = na
    var int barsHeld = 0
    var int openEntryTime = na
    var int stN = 0
    var int stWin = 0
    var float stSumRet = 0.0
    var int stSig = 0
    bool active = time >= fromAt and time < toAt
    if active
        bool eligibleOpen = not manualOnly or (time_tradingday == prevTradingDay and hour(time, SEOUL) >= 8)
        bool buy = not na(queuedStop) and not na(open) and eligibleOpen and open > queuedStop
        float tradeEntry = buy ? open : openEntry
        float tradeStop = buy ? queuedStop : openStop
        int tradeEntryTime = buy ? time : openEntryTime
        float tradeTarget = tradeEntry + tpR * (tradeEntry - tradeStop)
        bool occupied = not na(tradeEntry)
        int holdCount = buy ? 1 : barsHeld + 1
        int exitReason = 0
        float exitPrice = na
        if barstate.isconfirmed and occupied and barHasPrices
            if open <= tradeStop
                exitReason := EXIT_STOP
                exitPrice := open
            else if open >= tradeTarget
                exitReason := EXIT_TARGET
                exitPrice := open
            else if low <= tradeStop
                exitReason := EXIT_STOP
                exitPrice := tradeStop
            else if high >= tradeTarget
                exitReason := EXIT_TARGET
                exitPrice := tradeTarget
            else if holdCount >= HOLD_BARS
                exitReason := EXIT_TIME
                exitPrice := close
        bool sell = exitReason != 0
        bool eligibleClose = not manualOnly or (not session.islastbar and hour(time_close, SEOUL) >= 8)
        float signalPivot = na
        if barstate.isconfirmed
            bool stillOpen = occupied and barHasPrices and not sell
            openEntry := stillOpen ? tradeEntry : na
            openStop := stillOpen ? tradeStop : na
            openEntryTime := stillOpen ? tradeEntryTime : na
            barsHeld := stillOpen ? holdCount : 0
            queuedStop := na
            if not occupied and haveHistory and eligibleClose
                [pivot, stop] = findBreakout(strict)
                signalPivot := pivot
                queuedStop := stop
        if sell and tradeEntryTime >= startAt
            float tradeRet = exitPrice / tradeEntry - 1
            stN += 1
            stWin += tradeRet > 0 ? 1 : 0
            stSumRet += tradeRet
        if not na(signalPivot) and time >= startAt
            stSig += 1
    [stN, stWin, stSumRet, stSig]

'''

calls = []
for i in range(1, N_SYMBOLS + 1):
    calls.append(f'''string reg{i} = ticker.modify(sym{i} == "" ? syminfo.tickerid : sym{i}, session = session.regular)
string ext{i} = ticker.modify(sym{i} == "" ? syminfo.tickerid : sym{i}, session = session.extended)
[r{i}N, r{i}W, r{i}S, r{i}G] = request.security(reg{i}, "60", simStats(false, strictCup, takeProfitR, statStart, calcFrom, calcTo), lookahead = barmerge.lookahead_off, ignore_invalid_symbol = true)
[e{i}N, e{i}W, e{i}S, e{i}G] = request.security(ext{i}, "60", simStats(false, strictCup, takeProfitR, statStart, calcFrom, calcTo), lookahead = barmerge.lookahead_off, ignore_invalid_symbol = true)
[m{i}N, m{i}W, m{i}S, m{i}G] = request.security(ext{i}, "60", simStats(true, strictCup, takeProfitR, statStart, calcFrom, calcTo), lookahead = barmerge.lookahead_off, ignore_invalid_symbol = true)
''')
    for v in "rem":
        for k in "NWSG":
            calls.append(f'plot({v}{i}{k}, "s{i}_{v}{k}")\n')

OUT.write_text(header + funcs + sim + "".join(calls), encoding="utf-8", newline="\n")
assert funcs.strip() in OUT.read_text(encoding="utf-8")
print(OUT, len(OUT.read_text(encoding="utf-8")), "chars")
