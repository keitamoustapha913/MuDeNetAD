import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_chips import Chips, Inspector, offset, windows


class ChipsTest(unittest.TestCase):
    def setUp(self):
        self.profile = np.full(81, 12.0)
        self.profile[17:25] = 22
        self.profile[52:60] = 28
        self.image = np.zeros((49, 81, 3), "B")
        self.prior = np.zeros((49, 81), bool)
        self.parts = SimpleNamespace(typical=600, light=50)
        self.model = SimpleNamespace(parts=self.parts)
        self.chips = Chips(self.model, self.profile, 12, (60, 100))

    def test_learn_distinct_limits(self):
        valid = self.profile.copy()
        valid[17:25] -= 1
        with patch(
            "normal_parts.shared_chips.sections",
            side_effect=[[(self.profile, None, None)], [(valid, None, None)]],
        ):
            chips = Chips.learn(self.model, [self.image], [self.image])
        self.assertEqual(chips.limits, (72, 128))
        self.assertEqual(chips.base, 12)

    def test_offset_follows_missing_material(self):
        left, right = windows(self.profile)
        width = np.full(81, 12.0)
        self.assertLess(offset(width, self.profile, left, 12), 0)
        self.assertGreater(offset(width, self.profile, right, 12), 0)
        self.assertEqual(offset(self.profile, self.profile, right, 12), 0)

    def test_occlusion_and_independent_ends(self):
        width = self.profile.copy()
        width[52:60] = 14
        row = (width, np.eye(2, 3), self.image)
        with patch("normal_parts.shared_chips.sections", return_value=[row]):
            z = self.chips.options(self.image, self.prior)
            self.assertTrue(z["complete"][24, 57])
            self.assertFalse(z["complete"][24, 20])
            self.image[:, 64:72] = 100
            z = self.chips.options(self.image, self.prior)
            self.assertFalse(z["complete"].any())
            self.assertTrue(z["unguarded"].any())

    def test_fallback(self):
        prior = ~self.prior
        self.assertIs(self.chips.options(self.image, prior)["complete"], prior)
        self.assertIsNone(Chips.learn(None, [self.image], [self.image]))
        base = SimpleNamespace(predict=lambda im: prior)
        self.assertIs(Inspector(base, None).predict(self.image), prior)
