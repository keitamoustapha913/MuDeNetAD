import unittest

import numpy as np

from normal_parts.shared_fine_margin import audit, ring, sample


class MarginTests(unittest.TestCase):
    def test_ring_outside_only_and_clipped(self):
        mask = np.zeros((20, 20), bool)
        mask[:2, :2] = True
        edge = ring(mask)
        self.assertFalse((mask & edge).any())
        self.assertTrue(edge[6, 6])
        self.assertFalse(edge[7:].any())
        self.assertEqual(edge.sum(), 45)

    def test_difficult_replacement_keeps_controls_matched(self):
        mask = np.zeros((30, 30), bool)
        mask[10:20, 10:20] = True
        rng = np.random.default_rng(42)
        ref = np.random.default_rng(42)
        for _ in range(3):
            selected = sample(mask, rng, np.flatnonzero(ring(mask)))
            expected = sample(mask, ref, [])
            np.testing.assert_array_equal(selected[:256], expected[:256])
            np.testing.assert_array_equal(selected[640:], expected[640:])
            self.assertTrue(ring(mask).ravel()[selected[256:640]].all())
            self.assertTrue(mask.ravel()[selected[:256]].all())
            self.assertFalse(mask.ravel()[selected[256:]].any())
            self.assertEqual(len(selected), 1024)

    def test_separate_good_pixels_and_silent_misses(self):
        rows = [
            ("good", 0, 0, 9),
            ("physical", 10, 8, 15),
            ("physical", 6, 0, 0),
            ("logical", 200, 80, 150),
        ]
        metrics = audit(rows, [True, True, False, True], "physical")
        self.assertEqual(metrics[:5], (16, 8, 7, 9, 6))
        self.assertAlmostEqual(metrics[5], 100 / 3)
        self.assertEqual(metrics[6], 50)

    def test_no_predictions(self):
        self.assertEqual(
            audit([("logical", 20, 0, 0)], [False], "logical"), (20, 0, 0, 0, 20, 0, 0)
        )

    def test_ceiling_includes_silent_pixels(self):
        from normal_parts.shared_fine_margin_audit import ceiling

        self.assertEqual(ceiling(30, 0), 100)
        self.assertEqual(ceiling(30, 30), 0)
        self.assertEqual(ceiling(30, 20), 50)

    def test_combined_recount_counts_good_pixels_once(self):
        from normal_parts.shared_fine_margin_audit import summarize

        lines = [
            "example net7 joint_prior 50.000 1 50.000 1 57.143 1 50.000",
            "example net7 joint_prior logical_anomalies 4 2 0 2 1 50.000 50.000",
            "example net7 joint_prior structural_anomalies 4 2 0 2 1 50.000 50.000",
        ]
        rows = list(summarize(lines))
        self.assertEqual(rows[-1].split()[3:6], ["2", "2", "2"])
        lines[0] = lines[0].replace("57.143", "50.000")
        with self.assertRaises(ValueError):
            list(summarize(lines))
