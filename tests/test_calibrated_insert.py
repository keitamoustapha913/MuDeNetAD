from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from normal_parts.calibrated_insert import calibrate, practice
from normal_parts.slender_insert import slender


class CalibrationTests(TestCase):
    def test_histogram_agrees_with_strict_thresholds(self):
        raw = np.array([[-5, -2, 0], [1, 1.5, 5]], "f")
        truth = raw > 1
        net = Mock()
        net.raw.return_value = raw
        result = calibrate(net, [(np.zeros((2, 3, 3)), truth)])
        self.assertEqual(result["threshold"], 1)
        for level, dice in zip(
            np.arange(-4, 4.5, 0.5), result["practice"], strict=True
        ):
            mask = raw > level
            self.assertAlmostEqual(
                dice, 2 * (truth & mask).sum() / (truth.sum() + mask.sum())
            )

    def test_practice_keeps_the_original_photos_intact(self):
        image = np.zeros((90, 125, 3), np.uint8)
        altered, target = next(practice([image], slender, 3))
        self.assertFalse(image.any())
        self.assertGreater(altered[target].mean(), 0)
        self.assertEqual(target.shape, image.shape[:2])

    def test_select_scores_strong_masks_before_expansion(self):
        from unittest.mock import patch

        from normal_parts.practice_selection import select

        models = []
        for score in [0.2, 0.8, 0.6]:
            model = Mock()
            model.limits = {"practice": [0.1] * 12 + [score] + [0.99] * 4}
            models.append(model)
        with patch(
            "normal_parts.practice_selection.CalibratedInsert.learn", side_effect=models
        ) as fit:
            chosen = select([], [], 11)
        self.assertIs(chosen.net, models[1].net)
        self.assertEqual([call.args[2] for call in fit.call_args_list], [11, 12, 13])
