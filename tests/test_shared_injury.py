import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_injury import Injury, InjuryReview, calibration, choose, mix


class InjuryTests(unittest.TestCase):
    def test_deterministic_edits(self):
        tile = np.full((96, 96, 3), 130, "B")
        rng = np.random.default_rng(42)
        again = np.random.default_rng(42)
        for _ in range(12):
            image, label = mix(tile, rng)
            image2, label2 = mix(tile, again)
            np.testing.assert_array_equal(image, image2)
            np.testing.assert_array_equal(label, label2)
            self.assertEqual(image.shape, tile.shape)
            self.assertGreater(label.sum(), 0)
            self.assertTrue(np.all((label >= 0) & (label <= 1)))
        self.assertTrue((tile == 130).all())

    def test_calibration_selects_extent(self):
        tile = np.zeros((96, 96, 3), "B")
        label = np.zeros((96, 96), "f")
        label[32:64, 32:64] = 1
        logits = np.full((1, 1, 48, 48), -5, "f")
        logits[:, :, 16:32, 16:32] = -2
        logits[:, :, 20:28, 20:28] = 0
        with (
            patch("normal_parts.shared_injury.mix", return_value=(tile, label)),
            patch("normal_parts.shared_injury.dep.fields", return_value=logits),
        ):
            curve = calibration(None, [tile], 42)
        self.assertEqual(curve.argmax() + 1, 3)
        self.assertAlmostEqual(curve.max(), 1.0)

    def test_inactive(self):
        self.assertIsNone(Injury.learn([], [], 1))
        with patch("normal_parts.shared_injury.dent.banks", return_value=[]):
            self.assertIsNone(Injury.learn([1], [1], 7))

    def test_skip_missing_frames(self):
        model = Injury()
        model.models = [(None, (1, 10), None, [0, 1], 4, None)]
        with patch(
            "normal_parts.shared_injury.dent.items.crops",
            return_value=(None, np.array([np.nan])),
        ):
            self.assertFalse(dict(model.options(np.zeros((12, 12, 3)))))

    def test_prior_and_controls(self):
        prior, model = Mock(), Mock()
        old = np.eye(10, dtype=bool)
        prior.predict.return_value = old
        self.assertIs(InjuryReview(prior, model).predict(None), old)
        model.options.assert_not_called()
        model.options.return_value = [("held", old)]
        prior.predict.return_value = np.zeros_like(old)
        self.assertIs(InjuryReview(prior, model).predict(None), old)
        self.assertIsNone(choose(1, {"held": 1}))
        self.assertIsNone(choose(0, {"fixed": 1}))
        self.assertEqual(choose(0, {"fixed": 1}, "fixed"), "fixed")
