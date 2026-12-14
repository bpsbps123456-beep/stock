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
        for caption in ("진입 시<b>−8%", "3시간 후<b>−6%", "8시간 후<b>−4%"):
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
                self.assertIn("진입", text)
                self.assertIn("청산", text)
        page = self.check.BUNDLE.read_text(encoding="utf8")
        self.assertNotIn("모의", page)
        self.assertIn("증권사 계좌를 읽거나 주문을 보내지 않습니다", page)

    def test_stale_minute_and_entry_boundaries(self):
        self.check.edges()

    def test_h2_signals_and_peer_entries(self):
        with redirect_stdout(StringIO()):
            base, raw, _ = self.check.check_ledger()
        self.assertEqual((len(base), len(raw)), (425, 480))


if __name__ == "__main__":
    unittest.main()
