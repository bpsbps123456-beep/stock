"""예약 실행·놓친 날 표시(desk/ops.py, 2026-12-09)."""

import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from desk import config, ops


class GapTest(unittest.TestCase):
    def folder(self, names):
        d = Path(tempfile.mkdtemp())
        for n in names:
            (d / n).write_text("x", encoding="utf-8")
        return d

    def test_counts_krx_sessions_after_last_success_only(self):
        # 실패 보고서·누적 보고서는 성공으로 치지 않는다
        d = self.folder(["2026-12-04.md", "2026-12-07_run1_failed.md", "2026-12-04_cumulative.md"])
        gap = ops.briefing_gap(date(2026, 12, 9), d)
        self.assertEqual(gap["last"], "2026-12-04")
        self.assertEqual(gap["missed"], ["2026-12-07", "2026-12-08"])  # 주말 빼고, 오늘 빼고
        self.assertIn("2거래일", ops.gap_warning(date(2026, 12, 9), d))

    def test_no_warning_for_one_day_or_none(self):
        d = self.folder(["2026-12-07.md"])
        self.assertEqual(ops.briefing_gap(date(2026, 12, 9), d)["missed"], ["2026-12-08"])
        self.assertIsNone(ops.gap_warning(date(2026, 12, 9), d))
        self.assertIsNone(ops.gap_warning(date(2026, 12, 9), self.folder([])))

    def test_krx_holiday_is_not_missed(self):
        d = self.folder(["2026-12-24.md"])  # 12/25 성탄절은 한국 휴장
        self.assertEqual(ops.briefing_gap(date(2026, 12, 28), d)["missed"], [])


class DueTest(unittest.TestCase):
    def test_briefing_due(self):
        d = Path(tempfile.mkdtemp())
        at = lambda h, m, day=9: datetime(2026, 12, day, h, m, tzinfo=config.KST)  # noqa: E731
        self.assertFalse(ops.briefing_due(at(21, 0), d))            # PDF 전
        self.assertTrue(ops.briefing_due(at(22, 0), d))
        self.assertFalse(ops.briefing_due(at(22, 0, day=12), d))   # 토요일
        (d / "2026-12-09.md").write_text("x", encoding="utf-8")
        self.assertFalse(ops.briefing_due(at(23, 30), d))           # 오늘 이미 성공 → 다시 안 돈다


class InstallTest(unittest.TestCase):
    def test_script_wakes_and_catches_up(self):
        s = ops.install_script("C:/py/python.exe", Path("C:/repo"))
        for part in ("-WakeToRun", "-StartWhenAvailable", "-m desk scheduled", ops.TASK_NAME, "MultipleInstances IgnoreNew"):
            self.assertIn(part, s)
        self.assertEqual(s.count("New-ScheduledTaskTrigger -Daily"), len(ops.TASK_TIMES))


if __name__ == "__main__":
    unittest.main()
