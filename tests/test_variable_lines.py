import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.line_progress import replay
from normal_parts.variable_lines import envelope, expand, extend, gaps


class LineTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((80, 100), bool)
        self.mask[38:43, 10:90] = True
        self.image = np.zeros((*self.mask.shape, 3), np.uint8)
        self.image[36:45, 10:90] = 160

    def test_motion_envelope(self):
        train = np.zeros((8, 80, 100, 3), np.uint8)
        self.assertIsNone(envelope(train))
        train[::2, 20:50, 10:60] = 255
        x, y, w, h = envelope(train)
        self.assertLessEqual(x, 10)
        self.assertGreaterEqual(x + w, 60)
        self.assertLess(y + h, 70)

    def test_cross_sections(self):
        prior = self.mask.copy()
        prior[:, 50:] = False
        self.assertEqual(gaps(prior, self.mask), 8)
        self.assertEqual(gaps(self.mask, self.mask), 0)
        grown = expand(self.image, prior, self.mask, 0.01)
        self.assertTrue(grown[36:45, 30:70].all())
        self.assertFalse(grown[35].any())
        self.assertTrue(grown[prior].all())

    def test_overlap_and_support(self):
        model = Mock()
        model.predict.return_value = self.mask
        prior = np.roll(self.mask, 10, axis=0)
        self.assertIs(extend(model, self.image, prior), prior)
        with patch(
            "normal_parts.variable_lines.expand", return_value=np.ones_like(prior)
        ):
            self.assertIs(extend(model, self.image, self.mask), self.mask)

    def test_replay(self):
        old = {"a": [10, 2, 3]}
        trial = {
            "42": {
                "limit": 1,
                "images": {"a": {"value": 2, "mask": [10, 4, 5], "42": [10, 1, 1]}},
            }
        }
        options = {"a": {"42": [0] + [[10, 7, 10]] * 5}}
        self.assertEqual(
            replay(old, old, "42", "42", trial, options, "majority", 1), old
        )
        guard = {"a": [10, 0, 0]}
        self.assertEqual(
            replay(old, guard, "42", "42", trial, options, "majority", 1)["a"],
            [10, 7, 10],
        )
        trial["42"]["limit"] = 3
        with self.assertRaises(ValueError):
            replay(old, guard, "42", "42", trial, options, "majority", 1)
