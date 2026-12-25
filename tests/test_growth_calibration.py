import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.growth_calibration import CalibratedGrowth, calibrate, threshold
from normal_parts.growth_calibration_results import replay


class GrowthTests(unittest.TestCase):
    def setUp(self):
        self.counts = np.zeros((16, 5, 2), int)
        self.counts[2::4] = [10, 10]
        self.counts[::4, :2, 1] = 1
        self.report = {"primary": calibrate(self.counts)}

    def test_exact_and_clean_both_limit_additions(self):
        self.assertEqual(threshold(self.report, 40), 1)
        self.counts[1::4, :, 1] = 1
        self.assertIsNone(threshold({"primary": calibrate(self.counts)}, 40))

    def test_crop_scale_and_precision(self):
        self.counts[0, :, 1] = 1
        report = {"primary": calibrate(self.counts)}
        self.assertEqual(threshold(report, 64, upper=False), 1)
        self.assertIsNone(threshold(report, 128, upper=False))
        self.counts[2::4, :, 0] = 4
        self.assertIsNone(
            threshold({"primary": calibrate(self.counts)}, 40, upper=False)
        )

    def test_reject_invalid_controls(self):
        self.counts[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            calibrate(self.counts)

    def test_stale_predictions(self):
        with self.assertRaisesRegex(ValueError, "Missing current"):
            replay({"a": [2, 1, 1]}, {"a": [2, 0, 0]}, {}, self.report)

    @patch("normal_parts.growth_calibration.score")
    def test_only_grow_small_existing_masks(self, score):
        mask = np.zeros((100, 100), bool)
        prior = Mock()
        prior.predict.return_value = mask
        model = CalibratedGrowth(prior, Mock(), self.report)
        self.assertIs(model.predict(None), mask)
        mask[0, -1] = mask[0, 0] = True
        self.assertIs(model.predict(None), mask)
        score.assert_not_called()
        mask[0, -1] = False
        score.return_value = np.ones_like(mask, dtype=float)
        score.return_value[0, 1] = 2
        result = model.predict(None)
        self.assertTrue(result[0, :2].all())
        self.assertEqual(result.sum(), 2)
        self.assertEqual(mask.sum(), 1)
