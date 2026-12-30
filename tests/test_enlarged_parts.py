import unittest

import numpy as np

from normal_parts.enlarged_parts import (
    correlation,
    features,
    gradient,
    mask,
    radial,
    refine,
)
from normal_parts.enlarged_parts_results import extend


class EnlargedParts(unittest.TestCase):
    def test_correlation_ignores_uniform_brightness_and_rejects_flat_views(self):
        image = np.arange(25, dtype=np.float32).reshape(5, 5)
        self.assertAlmostEqual(correlation(image, image + 20), 1)
        self.assertAlmostEqual(correlation(image, -image), -1)
        self.assertEqual(correlation(image, np.zeros_like(image)), 0)

    def test_gradient_is_independent_of_row_stride(self):
        image = np.random.default_rng(42).integers(0, 64, (45, 70), dtype=np.uint8)
        view = image[:, 1:60]
        np.testing.assert_array_equal(gradient(view), gradient(view.copy()))
        self.assertLessEqual(gradient(view).max(), 120)

    def test_refine_and_project(self):
        y, x = np.indices((99, 99))
        im = (
            np.uint8(
                (np.hypot(x - 51, y - 48) >= 13) & (np.hypot(x - 51, y - 48) <= 24)
            )
            * 180
        )
        peak, r = refine(im, (0.8, 49, 49, 2))
        self.assertLessEqual(np.hypot(peak[1] - 51, peak[2] - 48), 2)
        self.assertLessEqual(abs(2 * r - 13), 3)
        score = features(radial(im, (peak, r))[None])
        self.assertGreater(score[0, 0].item(), 0)
        m = mask(im.shape, (peak, r), 12)
        self.assertTrue(m[48, 69])
        self.assertFalse(m[48, 51])
        self.assertFalse(m[48, 85])

    def test_uniform_profile(self):
        self.assertFalse(features(np.ones((2, 14, 32))).any())

    def test_controls_preserve_large_warning(self):
        record = {
            "agreement": 0.7,
            "outer": 12,
            "thresholds": [0.6, 2.0, 5.0],
            "images": {"a": [[0.5, 2.0, 7.0], 1.8, 6.5, 100, 80, 120]},
        }
        for area, expected in [(30, 30), (10, 120), (0, 120)]:
            _, options = extend({"a": (100, [[0, area]])}, record)["a"]
            self.assertEqual([o[1] for o in options], [area, area, area, expected])

    def test_reject_invalid_measurements(self):
        row = [[0.5, 2.0, 7.0], 1.8, 6.5, 100, 80, 120]
        for i, v in [
            (0, [0.4, 1, 5]),
            (0, [0.8, float("nan"), 6]),
            (1, 1.1),
            (2, 4),
            (3, 99),
            (4, 110),
            (5, 30),
        ]:
            bad = row.copy()
            bad[i] = v
            record = {
                "agreement": 0.7,
                "outer": 12,
                "thresholds": [0.6, 2.0, 5.0],
                "images": {"a": bad},
            }
            with self.subTest(field=i), self.assertRaises(ValueError):
                extend({"a": (100, [[0, 0]])}, record)
