import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.companion import CompanionInspector, expand, match, nearby, pairs


class TestCompanion(unittest.TestCase):
    def test_radius_excludes_reference(self):
        with patch(
            "normal_parts.companion.minima",
            return_value=np.array([[10, 10], [34, 42], [10, 51]]),
        ):
            np.testing.assert_array_equal(nearby(None, np.array([10, 10])), [[34, 42]])

    def test_pair_features(self):
        a, b = np.array([[1.0, 2.0]]), np.array([[2.0, 1.0]])
        np.testing.assert_array_equal(match(a, b, "solo"), b)
        np.testing.assert_array_equal(
            match(a, b, "paired"), [[1.0, 2.0, 2.0, 1.0, 1.0, 1.0]]
        )

    def test_only_positive_companions(self):
        with (
            patch(
                "normal_parts.companion.rank",
                return_value=[(1, 1.0), (2, 0.0), (3, -1.0)],
            ),
            patch(
                "normal_parts.hollow_extent.extent",
                side_effect=lambda n, im, p: np.arange(4) == p,
            ),
        ):
            np.testing.assert_array_equal(
                expand(None, 0, None, None, "paired"), [True, True, False, False]
            )

    def test_preserve_existing(self):
        base = Mock()
        mask = np.eye(2, dtype=bool)
        base.prior.predict.return_value = mask
        self.assertIs(CompanionInspector(base, Mock()).predict(None), mask)
        base.detector.proposals.assert_not_called()

    def test_pairs_repeat(self):
        im = np.random.default_rng(42).integers(
            256, size=(4, 80, 80, 3), dtype=np.uint8
        )
        a = pairs(im, 42, 80)
        b = pairs(im, 42, 80)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(set(a[2]), {0, 1})

    def test_no_candidates(self):
        im = np.zeros((1, 41, 41, 3), np.uint8)
        with patch("normal_parts.companion.minima", return_value=np.empty((0, 2), int)):
            a, b, y = pairs(im, 42, 3)
            self.assertEqual((a.shape, b.shape, y.shape), ((0, 9), (0, 9), (0,)))
