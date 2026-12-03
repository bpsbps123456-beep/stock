"""Embed timestamped public news from the frozen CSV in a standalone Pine v6 overlay."""

import csv
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render():
    with (HERE / "events.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    times = [int(datetime.fromisoformat(r["available_at"]).timestamp() * 1000) for r in rows]
    assert times == sorted(times)
    def literal(values):
        return ", ".join(json.dumps(v, ensure_ascii=False) for v in values)
    notes = [f'{r["symbol"]} · {r["fact"]}' + (" · 날짜만 확인, 뉴욕 일말 반영" if r["basis"] == "broker_day_end" else "")
             for r in rows]
    source = '''//@version=6
indicator("반도체 뉴스와 하락 회복", overlay = true, max_labels_count = 200)
// The archive contains only the reviewed 2026-06-01 through 2026-12-03 12:35 ET window.
// Add this companion to the existing price recovery indicator on an extended-session five-minute chart.
showLabels = input.bool(true, "기사 시각 표시")
sideA = input.string("끔", "기사 1 방향", options = ["끔", "긍정", "부정"], group = "추가 기사 1")
orgA = input.string("", "기사 1 원기관", group = "추가 기사 1")
atA = input.time(timestamp("03 Dec 2026 12:35 -0500"), "기사 1 공개 시각", group = "추가 기사 1")
sideB = input.string("끔", "기사 2 방향", options = ["끔", "긍정", "부정"], group = "추가 기사 2")
orgB = input.string("", "기사 2 원기관", group = "추가 기사 2")
atB = input.time(timestamp("03 Dec 2026 12:35 -0500"), "기사 2 공개 시각", group = "추가 기사 2")
windowMs = 48 * 60 * 60 * 1000
archiveStart = timestamp("03 Jun 2026 00:00 -0400")
archiveEnd = timestamp("03 Dec 2026 12:35 -0500")
'''
    for name, values in (("eventTime", times), ("eventSide", [int(r["direction"]) for r in rows]),
                         ("eventOrg", [r["origin"] for r in rows]), ("eventNote", notes)):
        source += f"var {name} = array.from({literal(values)})\n"
    source += '''
addOrigin(array<string> origins, string name) =>
    key = str.lower(str.trim(name))
    if not array.includes(origins, key)
        array.push(origins, key)

addManual(string side, string org, int at, int previous, array<string> positive, array<string> negative) =>
    active = side != "끔" and str.length(str.trim(org)) > 0 and at <= time_close and at > time_close - windowMs
    if active
        if side == "긍정"
            addOrigin(positive, org)
        else
            addOrigin(negative, org)
    active and at > previous ? str.format_time(at, "MM/dd HH:mm", "America/New_York") + " ET · " + side + " · " + org + "\\n" : ""

var int first = 0
var int afterLast = 0
var int positiveCount = 0
var int negativeCount = 0
var int state = 0
if barstate.isconfirmed and timeframe.isintraday
    int previous = nz(time_close[1], time)
    positive = array.new_string()
    negative = array.new_string()
    string details = ""
    while afterLast < array.size(eventTime) and array.get(eventTime, afterLast) <= time_close
        afterLast += 1
    while first < afterLast and array.get(eventTime, first) <= time_close - windowMs
        first += 1
    if first < afterLast
        for i = first to afterLast - 1
            int at = array.get(eventTime, i)
            string org = array.get(eventOrg, i)
            int side = array.get(eventSide, i)
            if side > 0
                addOrigin(positive, org)
            else
                addOrigin(negative, org)
            if at > previous
                details += str.format_time(at, "MM/dd HH:mm", "America/New_York") + " ET · " + (side > 0 ? "긍정 · " : "부정 · ") + org + " · " + array.get(eventNote, i) + "\\n"
    details += addManual(sideA, orgA, atA, previous, positive, negative)
    details += addManual(sideB, orgB, atB, previous, positive, negative)
    positiveCount := array.size(positive)
    negativeCount := array.size(negative)
    manualA = sideA != "끔" and str.length(str.trim(orgA)) > 0 and atA <= time_close and atA > time_close - windowMs
    manualB = sideB != "끔" and str.length(str.trim(orgB)) > 0 and atB <= time_close and atB > time_close - windowMs
    bool covered = (time_close >= archiveStart and time_close <= archiveEnd) or manualA or manualB
    state := covered and positiveCount >= 2 and positiveCount > negativeCount ? 1 : covered and negativeCount >= 2 and negativeCount > positiveCount ? -1 : 0
    if not covered
        positiveCount := na
        negativeCount := na
    if showLabels and str.length(details) > 0
        label.new(bar_index, high, "뉴스", yloc = yloc.abovebar, style = label.style_label_down, color = color.new(color.gray, 25), textcolor = color.white, size = size.tiny, tooltip = details)

bgcolor(state == 1 ? color.new(color.teal, 88) : state == -1 ? color.new(color.red, 88) : na, title = "48시간 같은 방향 기관 우세")
plot(positiveCount, "48h 긍정 기관", display = display.data_window)
plot(negativeCount, "48h 부정 기관", display = display.data_window)
plot(state, "뉴스 방향", display = display.data_window)
'''
    (HERE / "news_overlay.pine").write_text(source, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    render()
