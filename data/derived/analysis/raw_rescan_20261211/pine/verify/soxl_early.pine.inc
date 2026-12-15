// ─── 개장 전 신호등 시작 · SOXS 매수 쪽 관찰 전용 (2026-12-15) ───
const string FL_ET = "America/New_York"
const string FL_KR = "Asia/Seoul"
const string FL_NOTE = "SOXL 데이장 첫 5분 종가→04:00, 프리장 04:05→09:15 확정, 09:25 변경만 표시 (미국 동부).\n프리 하락은 초록, 데이 하락 후 프리 상승·보합은 빨강, 둘 다 상승·보합은 노랑입니다.\n회색은 대기 또는 자료 부족입니다. 매수·매도와 알림은 바꾸지 않습니다."
bool flShow = input.bool(true, "개장 전 신호등", group="SOXS · 관찰", tooltip=FL_NOTE, display=display.none)

flCheckpoint(int t) =>
    timestamp(FL_ET, year(t, FL_ET), month(t, FL_ET), dayofmonth(t, FL_ET) + (hour(t, FL_ET) >= 20 ? 1 : 0), 9, 25)

// SOXL 5분봉 안에서 네 시점의 종가를 모은다. 서로 다른 거래일의 값을 섞지 않는다.
flSamples() =>
    var int sampleDate = na
    var float firstPx = na
    var float dayEnd = na
    var float preStart = na
    var float preEnd = na
    var float later = na
    int check = flCheckpoint(time)
    bool isFirst = na(sampleDate) or sampleDate != check
    if isFirst
        sampleDate := check
        firstPx := na
        dayEnd := na
        preStart := na
        preEnd := na
        later := na
    int startMinute = check >= timestamp(FL_ET, 2026, 12, 7, 9, 25) ? 1260 : 1200
    int wall = hour(time, FL_ET) * 60 + minute(time, FL_ET)
    if time_close - time == 300000 and close > 0 and volume > 0
        if isFirst and wall == startMinute
            firstPx := close
        if wall == 235
            dayEnd := close
        if wall == 240
            preStart := close
        if wall == 550 and time_close == check - 600000
            preEnd := close
        if wall == 560 and time_close == check
            later := close
    float markPx = time_close - time == 300000 and close > 0 and volume > 0 ? close : na
    [sampleDate, firstPx, dayEnd, preStart, preEnd, later, time_close[0], markPx, time_close[1], markPx[1]]

[flDate, flFirst, flNight, flStart, flEnd, flLater, flBarEnd, flPrice, flPrevEnd, flPrevPrice] = request.security(ticker.inherit(syminfo.tickerid, "AMEX:SOXL"), "5", flSamples(), gaps=barmerge.gaps_off, lookahead=barmerge.lookahead_off, ignore_invalid_symbol=true)
// 실시간 큰 차트 봉의 종료 예정 시각으로 09:25를 앞당기지 않는다. 과거 봉은 해당 봉이 닫힐 때까지의 값만 쓴다.
int flClock = barstate.isrealtime ? math.min(timenow, nz(time_close, timenow)) : nz(time_close, time)
int flCheck = flCheckpoint(flClock)
bool flSame = not na(flDate) and flDate == flCheck
int flEarly = flCheck - 600000
bool flReady = flClock >= flEarly
bool flChart = syminfo.ticker == "SOXS" and chart.is_standard
float flDay = flChart and flSame and flClock >= flCheck - 325 * 60000 ? flNight / flFirst - 1 : na
float flPre = flChart and flSame and flReady ? flEnd / flStart - 1 : na
// 09:15 전에는 마지막으로 닫힌 5분봉만 보여 준다. 이 진행값은 색과 표본에 쓰지 않는다.
int flMarkAt = flBarEnd <= flClock ? flBarEnd : flPrevEnd
float flMark = flBarEnd <= flClock ? flPrice : flPrevPrice
bool flFresh = flSame and flMarkAt >= flCheck - 320 * 60000 and flMarkAt <= flClock and flClock - flMarkAt < 300000
float flLive = flChart and not flReady and flFresh ? flMark / flStart - 1 : na
// 초록은 프리만 있으면 확정할 수 있다. 나머지 두 색은 데이장 값까지 필요하다.
int flCode = na(flPre) ? 0 : flPre < 0 ? 1 : na(flDay) ? 0 : flDay < 0 ? 3 : 2
float flReview = flChart and flSame and flClock >= flCheck ? flLater / flStart - 1 : na
int flSecond = na(flReview) ? 0 : flReview < 0 ? 1 : na(flDay) ? 0 : flDay < 0 ? 3 : 2
bool flChanged = flClock >= flCheck and flSecond != flCode and flSecond > 0
string flDelta = flChanged ? " → " + str.format_time(flCheck, "HH:mm", FL_KR) + (flSecond == 3 ? " 빨강 ⚠" : flSecond == 2 ? " 노랑" : " 초록") : flClock >= flCheck and flCode > 0 and flSecond == 0 ? " · 재확인 불가" : ""
string flName = ( flCode == 3 ? "빨강" : flCode == 2 ? "노랑" : flCode == 1 ? "초록" : "회색") + flDelta
color flBg = flChanged and flSecond == 3 ? #A8253A : flCode == 3 ? #A8253A : flCode == 2 ? #805700 : flCode == 1 ? #086751 : #475569
string flTime = str.format_time(flEarly, "MM/dd HH:mm", FL_KR)
string flState = not flChart ? "SOXS 표준 봉 필요" : not flReady ? "판정 대기" : na(flPre) ? "프리 자료 부족" : flCode == 0 ? "데이 자료 부족" : flCode == 3 ? "데이 하락 후 반전·보합" : flCode == 2 ? "두 구간 상승·보합" : "프리 하락"
bool flStudy = flCheck >= timestamp(FL_ET, 2026, 12, 15, 9, 25) and flCode > 0
string flTip = FL_NOTE + "\n판정 " + flTime + " 한국 시각. 화살표 뒤는 재확인 색, 통계는 첫 색 기준입니다. 진행값은 최근 마감한 5분봉입니다. 야간 자료는 23시간 세션이 필요합니다."
const string FL_SAMPLE = "09:15 색과 09:25 보유 구분 기준. 2026년 기본 설정의 과거 발생 건수 / 관측 건수입니다. 3분기는 7~9월, 4분기는 10/1~12/11입니다.\n소표본이며 현재 확률이나 실제 계좌 기록이 아닙니다. 분모가 없으면 표본 없음으로 표시합니다."

flPct(float x) =>
    na(x) ? "—" : (x > 0 ? "+" : "") + str.tostring(x * 100, "0.00") + "%"

flCounts(string green, string yellow, string red) =>
    flCode == 1 ? green : flCode == 2 ? yellow : flCode == 3 ? red : "—"

string flPreText = flReady ? flPct(flPre) : na(flLive) ? "—" : flPct(flLive) + " (진행)"
string flMove = "데이 " + flPct(flDay) + " · 프리 " + flPreText
// ─── 개장 전 신호등 끝 ───
