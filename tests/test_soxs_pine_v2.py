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
