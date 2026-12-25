"""덧붙이기만 하는 원장·고정 대조군(desk/ledger.py, 2026-12-09)."""

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from desk import config, ledger, rule_log


class AppendTest(unittest.TestCase):
    def test_never_rewrites_existing_rows(self):
        path = Path(tempfile.mkdtemp()) / "x.jsonl"
        self.assertEqual(ledger.append(path, [{"date": "2026-12-01", "v": 1.0}], "date"), {"added": 1, "drift": 0})
        # 같은 날을 다른 값으로 다시 계산해도 원장은 그대로, 차이만 센다
        out = ledger.append(path, [{"date": "2026-12-01", "v": 1.1}, {"date": "2026-12-02", "v": 2.0}], "date")
        self.assertEqual(out, {"added": 1, "drift": 1})
        rows = ledger.read(path)
        self.assertEqual([(r["date"], r["v"]) for r in rows], [("2026-12-01", 1.0), ("2026-12-02", 2.0)])
        self.assertTrue(all("recorded_at" in r for r in rows))
        self.assertEqual(ledger.append(path, [{"date": "2026-12-02", "v": 2.0}], "date"), {"added": 0, "drift": 0})

    def test_two_writers_at_once_leave_one_row_per_day(self):
        path, real = Path(tempfile.mkdtemp()) / "x.jsonl", ledger.read

        def slow(p):                    # 읽고 나서 쓰기 전에 다른 쪽이 끼어들 틈을 만든다
            out = real(p)
            time.sleep(.05)
            return out
        rows = [{"date": f"2026-12-{d:02d}", "v": d} for d in range(1, 6)]
        with mock.patch.object(ledger, "read", slow):
            jobs = [threading.Thread(target=ledger.append, args=(path, rows, "date")) for _ in range(4)]
            [t.start() for t in jobs]
            [t.join() for t in jobs]
        self.assertEqual([r["date"] for r in ledger.read(path)], [r["date"] for r in rows])

    def test_lock_holds_across_processes_and_is_freed_when_one_dies(self):
        path = Path(tempfile.mkdtemp()) / "x.jsonl"
        code = "import sys,time; from desk import ledger\nwith ledger.exclusive(sys.argv[1]):\n print('잡음'.encode('ascii','replace').decode(), flush=True); time.sleep(60)"
        p = subprocess.Popen([sys.executable, "-c", code, str(path)], cwd=config.ROOT, stdout=subprocess.PIPE)
        try:
            p.stdout.readline()
            with self.assertRaises(TimeoutError), ledger.exclusive(path, wait=.2):
                pass
        finally:
            p.kill()
            p.communicate()
        self.assertEqual(ledger.append(path, [{"date": "2026-12-01"}], "date")["added"], 1)

    def test_broken_line_is_named_and_missing_newline_is_repaired(self):
        path = Path(tempfile.mkdtemp()) / "x.jsonl"
        path.write_text('{"date": "a"}\n{"date": "b"}', encoding="utf-8")
        ledger.append(path, [{"date": "c"}], "date")
        self.assertEqual([r["date"] for r in ledger.read(path)], ["a", "b", "c"])
        path.write_text('{"date": "a"}\n{"date": "b', encoding="utf-8")
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "x.jsonl의 2번째 줄"):
            ledger.append(path, [{"date": "c"}], "date")
        self.assertEqual(path.read_bytes(), before)

    def test_sim_rows_mark_reconstructed(self):
        path = Path(tempfile.mkdtemp()) / "sim.jsonl"
        sim = {"history": {"dates": ["2026-12-08", "2026-12-09"], "usd": [1.0, 1.1], "krw": [100.0, 110.0],
                           "etf_krw": [100.0, 101.0]}}
        ledger.record_sim(sim, path)
        self.assertEqual([r["reconstructed"] for r in ledger.read(path)], [True, False])

    def test_score_only_closed_months(self):
        path = Path(tempfile.mkdtemp()) / "score.jsonl"
        result = {"months": [
            {"month": "2026-12", "status": "닫힘", "forward": False, "late": True, "end": "2026-12-31",
             "returns": {"current": 0.01, "sma30_40_175": 0.02}},
            {"month": "2027-01", "status": "진행 중", "forward": True, "returns": {"current": 0.0, "sma30_40_175": 0.0}}]}
        ledger.record_score(result, path)
        self.assertEqual([r["month"] for r in ledger.read(path)], ["2026-12"])


class ControlTest(unittest.TestCase):
    def test_control_rule_is_the_pre_1121_live_rule(self):
        self.assertEqual(ledger.CONTROL_RULE, rule_log.RECORDS[0]["fingerprint"]["weekly_rule"])

    def test_rule_swap_restores_even_on_error(self):
        before = dict(config.RULE)
        with self.assertRaises(RuntimeError):
            with ledger.rule(ledger.CONTROL_RULE):
                self.assertEqual(config.RULE, ledger.CONTROL_RULE)
                raise RuntimeError
        self.assertEqual(config.RULE, before)

    def test_summary_counts_live_sessions_only(self):
        path = Path(tempfile.mkdtemp()) / "c.jsonl"
        rows = [{"date": "2026-12-07", "live": 100.0, "control": 100.0, "reconstructed": True},
                {"date": "2026-12-08", "live": 110.0, "control": 100.0, "reconstructed": True},
                {"date": "2026-12-09", "live": 121.0, "control": 105.0, "reconstructed": False}]
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        s = ledger.control_summary(path)
        self.assertEqual((s["sessions"], s["since"], s["through"]), (1, "2026-12-08", "2026-12-09"))
        self.assertAlmostEqual(s["live"], 0.10)
        self.assertAlmostEqual(s["control"], 0.05)
        self.assertEqual(ledger.control_summary(Path(tempfile.mkdtemp()) / "none.jsonl"), {"sessions": 0})


if __name__ == "__main__":
    unittest.main()
