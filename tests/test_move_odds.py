"""급등락 확률 기준표(move_odds_20261204): 창 등락·앞 결과 정의, 칸 고르기, Pine 기준표 배열 순서를 지킨다."""
import importlib.util
import json
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "data/derived/analysis/move_odds_20261204"
SPEC = importlib.util.spec_from_file_location("move_odds", DIR / "code/odds.py")
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)
ET = "America/New_York"


def bars(rows, day="2026-03-10"):
    """rows: [(HH:MM, high, low, close)] → 1분봉 DataFrame(ET, 봉 시작 시각)."""
    idx = pd.DatetimeIndex([pd.Timestamp(f"{day} {t}", tz=ET) for t, *_ in rows])
    h = [r[1] for r in rows]
    lo = [r[2] for r in rows]
    c = [r[3] for r in rows]
    return pd.DataFrame({"Open": c, "High": h, "Low": lo, "Close": c}, index=idx)


def pine_cell_idx(s, p, w, side, g, m, ng, nm=10):
    return ((((s * 2 + p) * 3 + w) * 2 + side) * ng + g) * nm + m


class MoveOddsTests(unittest.TestCase):
    def test_anchor_is_last_bar_starting_at_or_before_t_minus_window(self):
        # 09:00 봉과 13:00 봉: 13:00의 4시간 앞(09:00)은 그 봉 자체, 13:01은 09:00(09:01 봉 없음)
        d = bars([("09:00", 100, 100, 100), ("12:59", 90, 90, 90), ("13:00", 80, 80, 80), ("13:01", 85, 85, 85),
                  ("19:59", 85, 85, 85)])
        f = M.features(d)
        self.assertAlmostEqual(f["r240"].iloc[2], -0.20)
        self.assertAlmostEqual(f["r240"].iloc[3], -0.15)
        self.assertTrue(np.isnan(f["r240"].iloc[0]))       # 앞선 봉 없음

    def test_outcomes_start_at_next_bar_open(self):
        # 10:00 봉(종가 100)의 결과는 10:01 봉 시가(Open=Close로 둔 100)에서 잰다(1분 지연, v2)
        d = bars([("10:00", 100, 100, 100), ("10:01", 101, 99, 100), ("10:02", 104, 96, 100),   # 같은 봉 ±3% → 0.5
                  ("10:03", 100, 100, 100), ("10:04", 103.5, 100, 103), ("15:00", 103, 103, 103), ("19:59", 103, 103, 103)])
        f = M.features(d)
        self.assertEqual(f["entry"].iloc[0], 100)
        self.assertEqual(f["upfirst3_240"].iloc[0], 0.5)
        self.assertEqual(f["upfirst3_240"].iloc[2], 1.0)     # 10:02 신호 → 10:03 시가 100 → 10:04 고가 +3.5%
        self.assertAlmostEqual(f["mae_240"].iloc[0], -0.04)
        self.assertAlmostEqual(f["mfe_240"].iloc[0], 0.04)
        self.assertEqual(f["dn3_60"].iloc[0], 1.0)
        self.assertEqual(f["lower_240"].iloc[0], 0.0)        # 14:01 전 마지막 봉 종가 103 > 100

    def test_entry_bar_highs_count_but_signal_bar_does_not(self):
        # 신호 봉 자신의 고가는 결과에 안 들어가고, 진입 봉(다음 봉)의 고가·저가는 들어간다
        d = bars([("10:00", 110, 90, 100), ("10:01", 100, 100, 100), ("10:02", 100, 100, 100), ("19:59", 100, 100, 100)])
        f = M.features(d)
        self.assertEqual(f["mfe_240"].iloc[0], 0.0)
        self.assertTrue(np.isnan(f["upfirst3_240"].iloc[0]))
        self.assertEqual(f["neither3_240"].iloc[0], 1.0)

    def test_ok_requires_next_bar_same_session_and_data_end(self):
        d = bars([("10:00", 100, 100, 100), ("15:00", 100, 100, 100), ("15:59", 100, 100, 100), ("16:01", 100, 100, 100),
                  ("19:59", 100, 100, 100)])
        f = M.features(d)
        # 10:00 → 진입 15:00(+4h 19:00 ≤ 20:00) ok, 15:00 → 진입 15:59 ok, 15:59 → 진입 16:01(+4h 20:01) 아님
        self.assertEqual(list(f["ok"]), [True, True, False, False, False])

    def test_pick_uses_most_extreme_cell_with_enough_days(self):
        cells = [{"n_days": n} for n in (60, 40, 30, 21, 20, 19, 4, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0)]
        tw = {"cells": {"dn": cells, "up": cells}}
        self.assertEqual(M.MIN_DAYS, 20)
        self.assertEqual(M.pick(tw, -0.065), ("dn", 4))      # 5% 칸(20일)까지, 6% 칸은 19일이라 제외
        self.assertEqual(M.pick(tw, -0.20), ("dn", 4))       # 더 극단이어도 날 수가 모자라면 넓힌다
        self.assertEqual(M.pick(tw, 0.004), ("base", -1))
        self.assertEqual(M.pick(tw, 0.031), ("up", 2))

    def test_row_weighting_has_no_direction_bias_on_random_walk(self):
        # v1(날 평균)은 빨리 반등한 날을 과대 반영해 무작위 걸음에서도 급락 뒤 '+3% 먼저'가 65~70%였다
        null = json.loads((DIR / "results/null.json").read_text(encoding="utf-8"))
        for sym, seeds in null.items():
            for seed, cells in seeds.items():
                base = cells["base"]["upfirst3_240"]
                for key in ("dn5", "dn10", "up5", "up10"):
                    self.assertLess(abs(cells[key]["upfirst3_240"] - base), 0.08, (sym, seed, key))

    def test_tail_prob_log_interpolation(self):
        cdf = [1.0] + [0.5 / (2 ** i) for i in range(len(M.CDF_X) - 1)]
        p, over = M.tail_prob(cdf, 0.25)                     # 0과 0.5 사이 → 1과 0.5의 로그 중간
        self.assertAlmostEqual(p, np.sqrt(0.5))
        self.assertFalse(over)
        p, over = M.tail_prob(cdf, 99)
        self.assertTrue(over)
        self.assertEqual(p, cdf[-1])

    def test_pine_block_layout_matches_pine_index_formula(self):
        ng = len(M.GRID)
        tables = {}
        for s, sym in enumerate(M.SYMBOLS):
            tables[sym] = {}
            for p, per in enumerate(("y2026", "recent")):
                tab = {}
                for wi, w in enumerate(M.WINDOWS):
                    cells = {side: [{m: float(pine_cell_idx(s, p, wi, si, g, mi, ng)) for mi, m in enumerate(M.METRICS)}
                                    for g in range(ng)] for si, side in enumerate(("dn", "up"))}
                    tab[w] = {"cells": cells, "base": {m: 0.0 for m in M.METRICS}, "n_days_total": 1,
                              "cdf_dn": [0.0] * len(M.CDF_X), "cdf_up": [0.0] * len(M.CDF_X)}
                tables[sym][per] = tab
        block = M.pine_block(tables, {"built": "x", "y2026": ["2026-01-01", "2026-12-03"], "recent": ["2026-09-04", "2026-12-03"]})
        nums = parse_pine_array(block, "CELLS")
        self.assertEqual(nums, [float(i) for i in range(len(nums))])

    def test_committed_pine_matches_results(self):
        payload = json.loads((DIR / "results/tables.json").read_text(encoding="utf-8"))
        nums = parse_pine_array((DIR / "move_odds.pine").read_text(encoding="utf-8"), "CELLS")
        ng = len(M.GRID)
        for s, sym in enumerate(M.SYMBOLS):
            for p, per in enumerate(("y2026", "recent")):
                for wi, w in enumerate(M.WINDOWS):
                    for si, side in enumerate(("dn", "up")):
                        for g in (0, 4, 9):
                            for mi, m in enumerate(M.METRICS):
                                v = payload["tables"][sym][per][str(w)]["cells"][side][g][m]
                                got = nums[pine_cell_idx(s, p, wi, si, g, mi, ng)]
                                if v is None:
                                    self.assertEqual(got, -999)
                                else:
                                    self.assertAlmostEqual(got, v, places=3)


def parse_pine_array(src: str, name: str) -> list[float]:
    body = re.search(rf"f_{name}\(\) =>\n(.*?)\n    a\n", src, re.S).group(1)
    out = []
    for chunk in re.findall(r"array\.from\(([^)]*)\)", body):
        out += [float(x) for x in chunk.split(",")]
    return out


if __name__ == "__main__":
    unittest.main()
