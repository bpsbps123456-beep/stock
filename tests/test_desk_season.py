"""시즌 계기판(docs/desk_system.md §11.2): 확정값만 쓰는 모멘텀 성적, 성격 다이얼 선택, 경로 이어 붙이기, 종이 기록 잠금.

2026-12-08 급락 경계·두 다이얼(SOXX 20일선 현금)을 지우고 성격 다이얼만 남겼다. 그 전 종이 기록 줄(SOXX·두 다이얼 칸)도
그대로 읽혀야 한다."""

import unittest

import numpy as np

from desk import season as SE


class KnownIcTest(unittest.TestCase):
    def test_only_matured_values(self):
        ic = np.arange(30, dtype=float)
        kn = SE.known_ic(ic, horizon=5, window=4)
        # at t the newest usable ic index is t-5: mean of ic[t-8..t-5]
        self.assertTrue(np.isnan(kn[:5]).all())
        self.assertAlmostEqual(kn[12], np.mean(ic[4:8]))
        # changing values that are not matured yet must not move the known value
        later = ic.copy()
        later[8:] = -100
        self.assertAlmostEqual(SE.known_ic(later, 5, 4)[12], kn[12])


class ChooseTest(unittest.TestCase):
    def test_character_dial(self):
        self.assertEqual(SE.choose(0.1), "MOM")
        self.assertEqual(SE.choose(-0.01), "REV")
        self.assertEqual(SE.choose(float("nan")), "MOM")  # unmatured counts as working
        self.assertEqual(SE.choose(None), "MOM")

    def test_no_cash_or_second_dial_left(self):
        self.assertEqual(SE.DIAL["key"], "dial1")
        self.assertEqual((SE.DIAL["h"], SE.DIAL["K"]), (20, 20))
        self.assertFalse(hasattr(SE, "DIALS"))


class ChainTest(unittest.TestCase):
    def test_switch_uses_each_path(self):
        opn = {"MOM": np.array([1.0, 1.1, 1.21]), "REV": np.array([1.0, 0.9, 0.99])}
        cls = {"MOM": np.array([1.05, 1.15, 1.2]), "REV": np.array([0.95, 0.95, 1.0])}
        v = SE.chain(["MOM", "REV", "REV"], opn, cls)
        self.assertAlmostEqual(v[0], 1.05)                       # MOM open → close
        self.assertAlmostEqual(v[1], 1.1 * 0.95 / 0.9)           # MOM open→open, then REV open → close
        self.assertAlmostEqual(v[2], 1.1 * 0.99 / 0.9 * 1.0 / 0.99)  # REV open→open → close
        same = SE.chain(["MOM"] * 3, opn, cls)
        np.testing.assert_allclose(same, cls["MOM"])


class LedgerTest(unittest.TestCase):
    def test_lock_once(self):
        led = {"records": []}
        self.assertTrue(SE.append_record(led, {"session": "2026-11-20", "dial1": "REV"}))
        self.assertFalse(SE.append_record(led, {"session": "2026-11-20", "dial1": "MOM"}))
        self.assertEqual(led["records"][0]["dial1"], "REV")
        self.assertTrue(SE.append_record(led, {"session": "2026-11-19", "dial1": "MOM"}))
        self.assertEqual([r["session"] for r in led["records"]], ["2026-11-19", "2026-11-20"])
        self.assertEqual(led["start"], "2026-11-19")

    def test_session_after_skips_weekend_and_holiday(self):
        self.assertEqual(SE.session_after("2026-11-20"), "2026-11-23")
        self.assertEqual(SE.session_after("2026-11-25"), "2026-11-27")  # 11/26 추수감사절

    def test_paper_score_missing_day_keeps_previous_pick(self):
        days = ["2026-11-20", "2026-11-23", "2026-11-24"]
        opn = {"MOM": np.array([1.0, 1.1, 1.2]), "REV": np.array([1.0, 1.0, 0.9]), "QQQ": np.array([1.0, 1.0, 1.0])}
        cls = {k: v * 1.0 for k, v in opn.items()}
        # 2026-12-08 전 줄은 두 다이얼·SOXX 칸을 가진 채 남아 있어도 성격 다이얼 채점에 그대로 쓰인다
        recs = [{"session": "2026-11-20", "dial1": "REV", "dial2": "CASH", "soxx_up": False}]
        out = SE.paper_score(recs, days, opn, cls)
        self.assertEqual(out["missing"], ["2026-11-23", "2026-11-24"])
        self.assertAlmostEqual(out["dial1"], 0.9 - 1)  # REV kept on the missing days
        self.assertAlmostEqual(out["MOM"], 0.2)
        self.assertNotIn("dial2", out)


class LabelTest(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(SE.season_label(0.2)[0], "모멘텀 시즌")
        self.assertEqual(SE.season_label(-0.2)[0], "되돌림 시즌")
        self.assertEqual(SE.season_label(None)[0], "모멘텀 시즌")


if __name__ == "__main__":
    unittest.main()
