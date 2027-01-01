import unittest

import numpy as np

from context_palette_merge import refine
from context_palette_merge_audit import compare


class MergeTest(unittest.TestCase):
    def test_existing(self):
        x = np.array([True, True, False])
        y = np.array([True, False, False])
        self.assertIs(refine(x, y, "empty"), x)
        self.assertIs(refine(x, y, "smaller"), y)
        self.assertIs(refine(y, x, "smaller"), y)
        self.assertIs(refine(x, ~x, "smaller"), x)
        self.assertIs(refine(x, np.zeros_like(x), "color"), x)
        self.assertIs(refine(np.zeros_like(x), y, "smaller"), y)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            list(
                compare(
                    ["product", 42, {"a": [1, 1, 1]}, {}],
                    {"a": [1, 0, 0]},
                    {"a": [1, 0, 0]},
                )
            )

    def test_priority(self):
        from unittest.mock import Mock

        from context_palette_merge import PalettePriority

        inspector, support = Mock(), Mock()
        model = PalettePriority(inspector, support)
        image = np.zeros((4, 4, 3), np.uint8)
        prior = np.eye(4, dtype=bool)
        inspector.predict.return_value = prior
        for color in [~prior, np.zeros_like(prior)]:
            support.outlines.return_value = (prior, color, prior)
            np.testing.assert_array_equal(
                model.predict(image, prior.shape), refine(prior, color, "color")
            )
        inspector.predict.assert_called_once_with(image, prior.shape)
