import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_shaft_direction as review


class ShaftDirectionTests(unittest.TestCase):
    def test_only_unchanged_two_end_choices_are_recorded(self):
        both = np.array([True, True])
        rows = [(None, None), (both, both.copy()), (both, np.array([True, False]))]
        records = {}
        self.assertEqual(len(list(review.capture(rows, records))), 3)
        self.assertEqual(records, {1: 2})

    def test_distance_uses_eight_nearest_normal_examples(self):
        bank = np.arange(10, dtype=float)[:, None]
        np.testing.assert_allclose(
            review.distance(bank, np.array([[0], [9]])), [17.5, 17.5]
        )

    def test_one_unusual_end_overrides_rank_in_either_orientation(self):
        pair = np.array([[50.0, 50.0], [120.0, 50.0]])
        im = np.zeros((100, 180, 3), "B")
        model = ([100, 150], SimpleNamespace(length=30, radius=12))
        for order in [slice(None), slice(None, None, -1)]:
            rank = np.array([1.0, 2.0])[order]
            with (
                patch.object(
                    review.ends, "match", return_value=(pair[order], None, rank)
                ),
                patch.object(
                    review, "distance", return_value=np.array([5.0, 1.0])[order]
                ),
            ):
                prior, chosen = review.predict(im, model, (None, 1.0))
                self.assertTrue(prior[50, 130])
                self.assertTrue(chosen[50, 40])
                self.assertFalse(chosen[50, 130])
                for limit in [0.0, 5.0]:
                    _, fallback = review.predict(im, model, (None, limit))
                    np.testing.assert_array_equal(prior, fallback)

    def test_no_candidate_or_normal_examples_abstains(self):
        with patch.object(review.ends, "match", return_value=None):
            self.assertEqual(review.predict(None, None, None), (None, None))
        self.assertIsNone(review.calibrate([], [], [100, 150]))
