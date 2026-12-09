"""선택 편향 측정(gbrc/overfit.py)과 입력 자료 해시 목록(gbrc/manifest.py), 2026-12-09."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gbrc import manifest, overfit


class PboTest(unittest.TestCase):
    def test_noise_grid_is_overfit_and_real_edge_is_not(self):
        rng = np.random.default_rng(7)
        noise = rng.normal(0, 0.01, (400, 50))
        self.assertGreater(overfit.cscv_pbo(noise)["pbo"], 0.3)          # 고른 1위가 표본 밖에선 아무것도 아님
        edge = noise.copy()
        edge[:, 0] += 0.004                                              # 모든 구간에서 꾸준히 나은 설정
        out = overfit.cscv_pbo(edge)
        self.assertEqual((out["splits"], out["configs"]), (70, 50))
        self.assertLess(out["pbo"], 0.05)
        self.assertGreater(out["median_oos_percentile"], 0.9)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            overfit.cscv_pbo(np.zeros((100, 1)))
        with self.assertRaises(ValueError):
            overfit.cscv_pbo(np.zeros((100, 5)), blocks=7)


class EffectiveTrialsTest(unittest.TestCase):
    def test_near_duplicates_count_once(self):
        rng = np.random.default_rng(1)
        base = rng.normal(0, 0.01, (300, 3))
        copies = base[:, [0, 0, 1]] + rng.normal(0, 1e-5, (300, 3))
        self.assertEqual(overfit.effective_trials(np.column_stack([base, copies])), 3)


class DsrTest(unittest.TestCase):
    def test_luck_is_deflated(self):
        rng = np.random.default_rng(3)
        trials = rng.normal(0, 0.01, (250, 1000))
        sharpes = trials.mean(0) / trials.std(0, ddof=1)
        best = int(np.argmax(sharpes))
        self.assertLess(overfit.deflated_sharpe(trials[:, best], sharpes)["dsr"], 0.5)   # 1,000개 중 운 좋은 1위
        strong = rng.normal(0.003, 0.01, 250)
        self.assertGreater(overfit.deflated_sharpe(strong, sharpes)["dsr"], 0.95)

    def test_report_line(self):
        rng = np.random.default_rng(5)
        r = rng.normal(0, 0.01, (200, 20))
        line = overfit.report_line(r, chosen=0, generation=3)
        for part in ("PBO", "유효 시행", "DSR", "3세대"):
            self.assertIn(part, line)


class ManifestTest(unittest.TestCase):
    def test_write_verify_and_detect_change(self):
        d = Path(tempfile.mkdtemp())
        a, b = d / "a.csv", d / "b.jsonl"
        a.write_text("x,y\n1,2\n", encoding="utf-8")
        b.write_text('{"k": 1}\n', encoding="utf-8")
        out = d / "inputs_manifest.json"
        m = manifest.write(out, [b, a], provider="test")
        self.assertEqual([e["rows"] for e in m["files"]], [2, 1])
        self.assertEqual(len(manifest.sha12(m)), 12)
        self.assertEqual(manifest.verify(out)["combined_sha256"], m["combined_sha256"])
        a.write_text("x,y\n1,3\n", encoding="utf-8")
        with self.assertRaises(manifest.ManifestMismatch) as ctx:
            manifest.verify(out)
        self.assertIn("내용 바뀜", str(ctx.exception))
        b.unlink()
        with self.assertRaises(manifest.ManifestMismatch):
            manifest.verify(out)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["provider"], "test")

    def test_order_does_not_change_combined_hash(self):
        d = Path(tempfile.mkdtemp())
        files = []
        for n in ("x.txt", "y.txt"):
            (d / n).write_text(n, encoding="utf-8")
            files.append(d / n)
        self.assertEqual(manifest.build(files)["combined_sha256"], manifest.build(files[::-1])["combined_sha256"])


if __name__ == "__main__":
    unittest.main()
