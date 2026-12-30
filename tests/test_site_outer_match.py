import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_outer_match as outer


class OuterMatchTests(unittest.TestCase):
    def setUp(self):
        self.opening = np.zeros((11, 11), bool)
        self.opening[3:8, 3:8] = True
        self.template = np.random.default_rng(42).integers(1, 255, (11, 11)).astype("f")
        self.image = np.zeros((60, 80, 3), "B")

    def test_fill_does_not_change_match(self):
        sample = np.zeros((30, 40), "B")
        sample[5:16, 9:20] = self.template
        for intensity in (0, 255):
            sample[8:13, 12:17] = intensity
            scores, points = outer.match(sample, self.template, self.opening, 1)
            self.assertAlmostEqual(scores[0], 1, places=5)
            np.testing.assert_array_equal(points[0], [14, 10])

    def test_weak_match_cannot_trigger_prediction(self):
        ref = outer.Reference(None, None, 1, self.template, 1, None)
        net = Mock(region=self.opening)
        self.assertIsNone(ref.opening(net, self.image))
        net.scores.assert_not_called()

    def test_require_presence_and_unusually_bright_center(self):
        ref = outer.Reference(None, None, 1, self.template, 0.6, None)
        net = Mock(region=self.opening, limit=0.2)
        with patch.object(
            outer, "match", return_value=(np.array([0.85]), np.array([[14, 10]]))
        ):
            for presence, error in [(-1, 0.8), (1, 0.2), (1, 0.8)]:
                net.scores.return_value = np.array([presence]), np.array([error])
                mask = ref.opening(net, self.image)
                if presence > 0 and error > 0.2:
                    self.assertTrue(mask[20, 28])
                    self.assertEqual(mask.shape, self.image.shape[:2])
                else:
                    self.assertIsNone(mask)

    def test_color_precedence_and_no_update(self):
        color = Mock()
        mask = np.ones((60, 80), bool)
        color.predict.side_effect = [mask, mask, ~mask]
        ref = outer.Reference(None, None, 1, self.template, 0.6, color)
        with (
            patch.object(outer.core.Interior, "fit", return_value=None),
            patch.object(outer.data, "read", return_value=self.image),
        ):
            small, broad, empty = list(ref.inspect(["a", "b", "c"], [10, 1000, 0], 7))
        self.assertIsNone(small[1])
        self.assertIs(small[2], mask)
        self.assertIs(broad[1], mask)
        self.assertEqual(empty, (None, None, None))
