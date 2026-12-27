import hashlib
import unittest
from unittest.mock import patch

from lora_precision import records
from lora_precision.earlier import earlier
from lora_precision.study import analyze, spearman


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = analyze()

    def test_data_digests(self):
        root = records.DATA.parent
        manifest = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
        checks = {name: sha for sha, name in (line.split("  ") for line in manifest)}
        files = {p.relative_to(root).as_posix() for p in root.glob("*/*") if p.is_file()}
        self.assertEqual(checks.keys(), files)
        for name, expected in checks.items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected, name)

    def test_measured_vs_matched(self):
        a = self.report["summary"]["adaptive"]
        self.assertAlmostEqual(a["ms"], 27827.262, places=3)
        self.assertAlmostEqual(a["block_ms"], 10339.882, places=3)
        self.assertAlmostEqual(a["block_saved_pct"], 2.97554, places=4)
        self.assertAlmostEqual(a["write_pct"], 0.24344, places=4)
        self.assertLess(a["median_saved_ms"], self.report["median_abs_repeat_gap_ms"])

    def test_image_averages_and_counterexample(self):
        a = self.report["summary"]["adaptive"]
        self.assertAlmostEqual(a["mae"], 4.028455, places=5)
        self.assertAlmostEqual(a["ssim"], 0.943786, places=5)
        self.assertLess(a["roi_ssim"], self.report["summary"]["int8"]["roi_ssim"])
        exceptions = set(self.report["cases"]) - set(self.report["beats_all_three_on_both_metrics"])
        self.assertEqual(exceptions, {"cafe_6419"})

    def test_future_only(self):
        p = self.report["prediction"]
        self.assertAlmostEqual(p["adaptive"]["rho"], 0.9676154)
        self.assertEqual(p["adaptive"]["hits_of_14"], 12.5)
        self.assertGreater(p["prior"]["rho"], p["adaptive"]["rho"])
        original = records.rows("audit.csv")
        for r in original:
            if r["step"] == "1":
                r.update(error_write="99999", delta16="99999")
        with patch("lora_precision.study.rows", return_value=original):
            from lora_precision.study import future_errors

            _, energy = future_errors(self.report["cases"][:3])["cafe_3721"]
            self.assertAlmostEqual(energy, 107669333.00544548, places=4)

    def test_direct_output_vs_gram_score(self):
        gaps = self.report["max_relative_gram_gap"]
        self.assertEqual(len(gaps), 3)
        self.assertLess(max(gaps.values()), 2.4e-6)

    def test_rank_inputs(self):
        self.assertEqual(spearman([7, 2, 4], [1, 3, 2]), -1)
        with self.assertRaises(ValueError):
            spearman([1, 1], [2, 3])

    def test_budget_extremes(self):
        sweep = self.report["offline_write_pct"]
        self.assertEqual(set(sweep[0].values()), {0})
        self.assertEqual(len(set(sweep[28].values())), 1)
        for arm in sweep[0]:
            values = [r[arm] for r in sweep.values()]
            self.assertEqual(values, sorted(values))
            self.assertEqual(sweep[14][arm], self.report["summary"][arm]["write_pct"])

    def test_probe_and_stability(self):
        self.assertEqual(list(self.report["routes"].values()), [47, 48, 17])
        trial = self.report["short_probe"]
        self.assertEqual(trial["probed"], 10)
        self.assertEqual(list(trial["shared_of_56"].values()), [54, 54, 55])
        self.assertAlmostEqual(trial["mean_saved_ms"], 2.43, places=5)

    def test_recorded_answers_are_checked(self):
        corrupted = records.load("routes.json")
        corrupted["alpine_4931"]["adaptive"].pop()
        with (
            patch.object(records, "load", return_value=corrupted),
            self.assertRaisesRegex(ValueError, "decision mismatch"),
        ):
            records.reconstruct(self.report["cases"])

    def test_disabled_branch_cannot_pass(self):
        data = records.rows("controls.csv")
        data[0]["disabled_error"] = "0"
        with (
            patch.object(records, "rows", return_value=data),
            self.assertRaisesRegex(ValueError, "negative control"),
        ):
            records.check_controls()

    def test_companion_studies(self):
        result = earlier()
        self.assertAlmostEqual(result["branch_ms"]["4"]["packed"], 12.0734, places=4)
        self.assertEqual(result["prefix"]["12/6"]["same_plan"], 6)
        self.assertEqual(result["localization"]["wo3_adjusted"]["top_box"], 36)
        self.assertEqual(result["localization"]["rgb_adjusted"]["top_box"], 20)
