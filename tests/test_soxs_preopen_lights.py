"""SOXS 개장 전 표. 원본 매매·알림과 계절별 표본을 별도로 검증한다."""

from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import re
import unittest

A = Path(__file__).resolve().parents[1] / "data/derived/analysis"
PINE = A / "raw_rescan_20261211/pine"
OLD = {
    "r1": A / "red_run_short_20261207/r1_soxs.pine",
    "day": PINE / "soxs_keeps_going.pine",
    "gap": PINE / "soxl_kimchi_gap.pine",
}
CURRENT = {k: p.with_name(p.stem + "_v3.pine") for k, p in OLD.items()}
CURRENT["astra"] = A / "astra_20261214/gpt-6.3-astra-indicator-soxs.pine"
LIGHTS = A / "soxs_lights_20261215"
COLORS = ("green", "yellow", "red")


def read(p):
    return p.read_text(encoding="utf8")


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def color(day, pre):
    if pre == "":
        return "gray"
    if float(pre) < 0:
        return "green"
    if day == "":
        return "gray"
    return "red" if float(day) < 0 else "yellow"


class PreopenLights(unittest.TestCase):
    def test_display_only(self):
        # Match all three studies byte for byte except the heading and table.
        core = read(PINE / "verify/soxl_early.pine.inc").strip()
        for key, old in OLD.items():
            with self.subTest(key):
                before = read(old)
                after = read(CURRENT[key])
                self.assertEqual(after.count(core), 1)
                self.assertNotIn("flShow ? 8 : 6", after)
                self.assertIn(", 2, 4, flBadge,", after)
                self.assertIn(", 2, 5, flInfo,", after)
                self.assertIn("tooltip=flStats", after)
                self.assertEqual(after.count("if flShow\n"), 1)
                after = after.split("    if flShow\n")[0]
                after = after.replace(core + "\n\n", "")
                after = after.replace('// v3 · 매매와 알림은 v2 그대로, 개장 전 관찰 행만 추가.\n', "")
                after = after.replace(' v3",', ' v2",')
                clean = lambda s: re.sub(r"(?m)^indicator\(.*$", "", s).rstrip()
                self.assertEqual(clean(before), clean(after))
        for old in (PINE / "soxs_rest_and_go_v3.pine",
                    A / "soxs_early_low_hold_20261211/soxs_low_rebound.pine"):
            self.assertNotIn("flShow", read(old))

    def test_astra_slot_boundaries(self):
        source = read(CURRENT["astra"])
        start = source.index("// ─── SOXS 동시간대 손절 시작")
        block = source[start:source.index("// ─── SOXS 동시간대 손절 끝")]
        self.assertIn('input.bool(true, "SOXS 15분 LONG · 동시간대 손절"', block)
        self.assertIn('useSlotStop and syminfo.ticker == "SOXS" and chart.is_standard and '
                      'timeframe.isminutes and timeframe.multiplier == 15 and atrLen == 14 and stopAtr == 1.5', block)
        self.assertIn("if slotApplies and barstate.isconfirmed and not na(atrV) and close > 0", block)
        for fn in ("hour", "minute"):
            self.assertIn(fn + '(time_close, "America/New_York")', block)
        self.assertIn("float slotRatio = atrV / close", block)
        self.assertIn("for j = 0 to 19", block)
        self.assertLess(block.index("if previousRatio <= slotRatio"), block.index("array.set(slotHistory,"))
        self.assertIn("(slotHead + 1) % 20", block)
        self.assertIn("slotKnown == 20 and slotBelow >= 10", block)
        self.assertNotIn("longSig", block)
        self.assertEqual(source.count("tLongK :="), 1)
        self.assertEqual(source.count("tStop :="), 2)
        self.assertIn('float baseStop = close - stopAtr * atrV\n        float riskL = tEntry - baseStop', source)
        self.assertIn("tT1 := tEntry + t1R * riskL\n        tT2 := tEntry + t2R * riskL", source)
        self.assertIn("기존 1.5 ATR 고정 손절", source)

    def test_astra_original_and_license(self):
        source = read(CURRENT["astra"])
        license_text = "\n".join(("// " + s).rstrip() for s in read(CURRENT["astra"].parent / "LICENSE.astra").splitlines())
        self.assertIn(license_text, source)
        self.assertIn('timeframe.multiplier == 15', source)
        self.assertIn('if flPanel', source)
        # Remove only the slot stop and its labels. Keep the upstream hash immutable.
        start = source.index("// ─── SOXS 동시간대 손절 시작")
        end = "// ─── SOXS 동시간대 손절 끝 ───\n\n"
        source = source[:start] + source[source.index(end) + len(end):]
        entry = (
            "        // 목표 두 개는 기존 손절폭으로 계산하고, 실제 손절폭은 진입 때 한 번만 정한다.\n"
            "        float baseStop = close - stopAtr * atrV\n"
            "        float riskL = tEntry - baseStop\n"
            "        tLongK := slotWide ? 3.0 : stopAtr\n"
            "        tSlotReady := slotKnown == 20\n"
            "        tStop := close - tLongK * atrV"
        )
        label = (
            '        string stopLabel = tSide == 1 and slotApplies ? "Stop · " + str.tostring(tLongK, "0.0")'
            ' + " ATR" + (tSlotReady ? "" : " (준비 중)") : "Stop"\n'
            '        f_row(r, stopLabel, f_num(tStop, fp), C_BEAR)'
        )
        # 사용자 요청(2026-12-15): 원·세모 기본 숨김, 1차 익절 점선 강조. 표시만 되돌려 원본과 비교한다.
        for ours, upstream in (
            (entry, "        tStop := close - stopAtr * atrV\n        float riskL = tEntry - tStop"),
            (label, '        f_row(r, "Stop", f_num(tStop, fp), C_BEAR)'),
            ('slotApplies ? "ASTRA · 동시간대" : "GPT-6.3 ASTRA"', '"GPT-6.3 ASTRA"'),
            ('input.bool(false, "Show swing points and breaks"', 'input.bool(true, "Show swing points and breaks"'),
            ("color C_T1     = #00873E\n", ""),
            ("tT1, color = C_T1, style = line.style_dashed, width = 3)",
             "tT1, color = color.new(C_BULL, 30), style = line.style_dashed, width = 1)"),
            ("format.mintick), C_T1, color.white)", "format.mintick), color.new(C_BULL, 45), #0B0E14)"),
        ):
            self.assertEqual(source.count(ours), 1, ours)
            source = source.replace(ours, upstream)
        # Restore just the upstream text and compare to the pinned MIT revision.
        source = source[:source.index(license_text)] + source[source.index("//@version=6"):]
        source = source.replace('Indicator · SOXS 개장 전 신호등", shorttitle = "Astra SOXS"',
                                'Indicator", shorttitle = "Astra"')
        source = source[:source.index("// ─── 개장 전 신호등 시작")] + "int    PANEL_ROWS = 14\n" + source[source.index("var table panel ="):]
        i = source.index("    if flPanel\n")
        source = source[:i] + source[source.index("\n    if tSide != 0", i):]
        self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),
                         "a012b50f6b8eb4fa2443948b47491d53e493e7e148065b70b6ca2d093810e9b9")

    def test_classification_and_causality(self):
        core = read(PINE / "verify/soxl_early.pine.inc")
        self.assertIn("barmerge.lookahead_off", core)
        self.assertNotIn("lookahead_on", core)
        self.assertIn("math.min(timenow", core)
        self.assertIn("flDate == flCheck", core)
        self.assertIn("flEarly = flCheck - 600000", core)
        self.assertIn("flReady = flClock >= flEarly", core)
        self.assertIn("wall == 550 and time_close == check - 600000", core)
        self.assertIn("wall == 560 and time_close == check", core)
        self.assertIn("flClock >= flCheck and flSecond != flCode and flSecond > 0", core)
        self.assertIn("eT < flCheck", read(CURRENT["r1"]))
        self.assertIn("target == flCheck + 5 * 60000", read(CURRENT["day"]))
        for path in CURRENT.values():
            self.assertIn("flName +" if path == CURRENT["astra"] else "flBadge =", read(path))
        self.assertIn("flSame and flReady ? flEnd / flStart - 1", core)
        self.assertIn("flCheck >= timestamp(FL_ET, 2026, 12, 15, 9, 25)", core)
        self.assertIn("na(flPre) ? 0 : flPre < 0 ? 1 : na(flDay) ? 0 : flDay < 0 ? 3 : 2", core)
        self.assertNotIn("flLive", next(s for s in core.splitlines() if s.startswith("int flCode")))
        self.assertNotIn("alert(", core)
        self.assertNotIn("strategy.", core)
        self.assertEqual([color(*v) for v in [("", "-1"), ("", "0"), ("-1", "0"), ("0", "0"), ("0", "")]],
                         ["green", "gray", "red", "yellow", "gray"])
        days = records(LIGHTS / "lights.csv")
        self.assertEqual(len(days), 116)
        for d in days:
            self.assertEqual(d["color"], color(d["day"], d["pre"]), d["date"])
            self.assertEqual(int(d["opening"]) - int(d["check"]), 300_000_000_000)

    def test_historical_counts_from_trades(self):
        # Independent of groups.csv. R1 uses open_stop, not the whole trade's result.
        events = defaultdict(list)
        early = {r["date"]: r["color15"] for r in records(LIGHTS / "earlier/days.csv")}
        for r in records(A / "r1_entry_20261215/flow/events.csv"):
            if r["period"] in ("Q3", "Q4"):
                events["r1", "held", r["period"], early[r["session"]]].append(int(r["open_stop"]))
        for r in records(LIGHTS / "opportunities.csv"):
            if r["rule"] in ("gap", "day", "astra"):
                outcome = r["stop30"] == "True" if r["rule"] == "astra" else float(r["remaining"]) < 0
                events[r["rule"], r["kind"], r["window"], early[r["date"]]].append(outcome)

        def rate(key, side, quarter, light):
            values = events[key, side, quarter, light]
            return f"{sum(values)}/{len(values)}" if values else "표본 없음"

        for key, side in [("r1", "held"), ("day", "new"), ("gap", "held"), ("astra", "held"), ("astra", "new")]:
            with self.subTest(key=key, side=side):
                src = read(CURRENT[key])
                for q, label in [("Q3", "flOlder"), ("Q4", "flRecent")]:
                    values = [rate(key, side, q, c) for c in COLORS]
                    if key == "astra":
                        if q == "Q4":
                            continue
                        label = "flHeld" if side == "held" else "flNew"
                        values = [v if v == rate(key, side, "Q4", c) == "표본 없음"
                                  else v + " → " + rate(key, side, "Q4", c) for c, v in zip(COLORS, values)]
                    expected = ", ".join(f'"{v}"' for v in values)
                    self.assertIn(f"{label} = flCounts({expected})", src)


if __name__ == "__main__":
    unittest.main()
