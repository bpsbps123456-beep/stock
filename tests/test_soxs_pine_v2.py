"""SOXS Pine 지표와 사용자가 복사하는 배포본이 일치하는지 확인한다."""

from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
import unittest


def _verification():
    root = Path(__file__).resolve().parents[1]
    path = root / "data/derived/analysis/raw_rescan_20261211/pine/verify/check_v2.py"
    spec = spec_from_file_location("soxs_pine_v2_check", path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SoxsPineV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = _verification()

    def test_canonical_defaults_and_peer_logic(self):
        self.assertEqual(set(self.check.sources()), {"r1", "b50", "gap", "day", "low"})

    def test_copy_page_matches_all_sources(self):
        self.check.check_bundle(self.check.sources())

    def test_latest_rest_and_go_is_selected_first(self):
        page = self.check.BUNDLE.read_text(encoding="utf8")
        nav = page.split("<nav ", 1)[1].split("</nav>", 1)[0]
        self.assertIn('data-key="b50" data-file="soxs_rest_and_go_v3.pine" aria-pressed="true"',
                      nav.split("</button>", 1)[0])
        self.assertEqual(nav.count('aria-pressed="true"'), 1)
        for caption in ("매수 시<b>−8%", "3시간 후<b>−6%", "8시간 후<b>−4%"):
            self.assertIn(caption, page)
        pine = self.check.sources()["b50"]
        self.assertIn("targetPct = input.float(2.0,", pine)
        self.assertIn('alertcondition(stepEvent, "손절선 변경"', pine)
        self.assertIn('plot(stopOnBar, "적용 손절선"', pine)
        self.assertIn('hour(stamp, KST) >= 8', pine)
        self.assertIn("int age = stamp - entered", pine)

    def test_plain_signal_names_and_order_notice(self):
        for key, text in self.check.sources().items():
            with self.subTest(indicator=key):
                self.assertNotIn("모의", text)
                # 12/14 사용자 결정: 라벨·알림 문구는 매수·매도. 입력 이름과 데이터 창 값 이름은 유지
                self.assertIn('"매수 ', text)
                self.assertIn('"매도 ', text)
                for line in text.splitlines():
                    if "label.new(" in line or " alert(" in line:
                        self.assertNotIn("진입", line)
                        self.assertNotIn("청산", line)
        page = self.check.BUNDLE.read_text(encoding="utf8")
        self.assertNotIn("모의", page)
        self.assertIn("증권사 계좌를 읽거나 주문을 보내지 않습니다", page)

    def test_rest_volatility_uses_closed_bars_and_previous_twenty(self):
        source = self.check.sources()["b50"]
        self.assertIn('input.bool(true, "고변동 매수 시 손절폭 2배"', source)
        self.assertIn("bool slotEnabled = useSlotStop and stopMode == TIMED", source)
        slot = source[source.index("slot15() =>"):source.index("slotText(int score)")]
        self.assertIn("ta.atr(14)", slot)
        self.assertIn("float ratio = atr15 / close", slot)
        self.assertIn("hour(time_close, ET) * 4 + int(minute(time_close, ET) / 15)", slot)
        self.assertIn("for j = 0 to 19", slot)
        self.assertLess(slot.index("if prior <= ratio"), slot.index("array.set(ratios,"))
        self.assertIn("score := known == 20 ? below : na", slot)
        self.assertIn("(head + 1) % 20", slot)
        self.assertIn("[score[1], time_close[1]]", slot)
        self.assertIn('request.security(syminfo.tickerid, "15", slot15()', slot)
        self.assertIn("lookahead=barmerge.lookahead_on", slot)
        self.assertIn("slotEnd <= time ? slotScore : na", slot)

    def test_rest_factor_stays_from_entry_to_exit(self):
        source = self.check.sources()["b50"]
        old = (self.check.PINE / "soxs_rest_and_go_v3.pine").read_text(encoding="utf8")
        self.assertNotIn("useSlotStop", old)
        self.assertEqual(source.count("entryScore :="), 2)
        self.assertEqual(source.count("entryFactor :="), 2)
        self.assertIn("entryScore := confirmedScore", source)
        self.assertIn("entryFactor := slotEnabled and not na(entryScore) and entryScore >= 10 ? 2 : 1", source)
        self.assertIn("stopPx := stopLine(entryPx, stage, entryFactor)", source)
        self.assertIn("stopLine(entryPx, visibleStep, entryFactor)", source)
        self.assertIn("widthFor(stepLevel, entryFactor)", source)
        self.assertIn("widthText(stopStep, entryFactor)", source)
        self.assertLess(source.index("sellEvent := true"), source.index("entryFactor := 1"))
        for start, end in (("phaseAt(int", "nextStepText(int"), ("soxxBack(simple", "marketName(int"),
                           ("targetPx := open", "entryAt := time"), ("// 4. 확정", "alertcondition(stepEvent")):
            self.assertEqual(old[old.index(start):old.index(end)], source[source.index(start):source.index(end)])
        page = self.check.BUNDLE.read_text(encoding="utf8")
        for width in (16, 12, 8):
            self.assertIn(f"고변동<b>−{width}%</b>", page)

    def test_five_tables_share_rows_and_stages(self):
        # 2026-12-14 사용자 요청: 어느 표를 봐도 같은 줄·같은 용어·같은 단계
        src = self.check.sources()
        blocks = {self.check.ui_block(text) for text in src.values()}
        self.assertEqual(len(blocks), 1)
        block = blocks.pop()
        for text in ("매도 누적 · 최대 낙폭", "지금", "매수가 · 손절 · 목표", "일정 (한국)", "최근 매도 (한국)",
                     "① 관망", "② 감시", "③ 매수 대기", "④ 보유", "이후 ", "건 · 승률 ", "지금 팔면 누적"):
            self.assertIn(text, block)
        for key, text in src.items():
            with self.subTest(indicator=key):
                self.assertIn("var table", text.split(self.check.UI_END, 1)[1])
                for old in ("확정 누적", "청산 낙폭", "평가 최대낙폭", "비교용 시가 (한국)", "현재 선행 · 기본값", "08~24시 진입", "panelRow(",
                            "청산 누적 · ", "최근 청산", "진입 대기", "평가 누적 "):
                    self.assertNotIn(old, text)

    def test_stale_minute_and_entry_boundaries(self):
        self.check.edges()

    def test_h2_signals_and_peer_entries(self):
        with redirect_stdout(StringIO()):
            base, raw, _ = self.check.check_ledger()
        self.assertEqual((len(base), len(raw)), (425, 480))


if __name__ == "__main__":
    unittest.main()
