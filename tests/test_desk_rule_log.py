"""실전 주문 규칙 변경 기록(desk/rule_log.py, 2026-12-09). 기록 없이 실전 값을 바꾸면 실패한다."""

import unittest

from desk import rule_log as R


class RuleLogTest(unittest.TestCase):
    def test_live_values_match_latest_record(self):
        self.assertEqual(R.fingerprint(), R.RECORDS[-1]["fingerprint"],
                         "실전 주문 규칙 값이 바뀌었습니다. desk/rule_log.py RECORDS 끝에 변경 기록(필수 칸 전부)을 먼저 더하세요.")

    def test_every_record_is_complete_and_ordered(self):
        dates = []
        for rec in R.RECORDS:
            self.assertEqual(set(rec), set(R.FIELDS), rec.get("date"))
            for field in R.FIELDS:
                self.assertTrue(rec[field], f"{rec['date']} {field} 비어 있음")
            dates.append(rec["date"])
        self.assertEqual(dates, sorted(dates))

    def test_each_record_changes_something(self):
        for before, after in zip(R.RECORDS, R.RECORDS[1:]):
            self.assertNotEqual(before["fingerprint"], after["fingerprint"], after["date"])


if __name__ == "__main__":
    unittest.main()
