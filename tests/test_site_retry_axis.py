import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_retry_axis import alternative, refine, review
from normal_parts.site_retry_axis_results import revise


class TestAxisReview(unittest.TestCase):
    def test_best_plausible_direction_preserves_ranking(self):
        self.assertEqual(alternative(np.array([1, 68, 75, 80]), [54, 80], 6), 2)
        self.assertIsNone(alternative(np.array([1, 47, 87]), [54, 80], 6))

    def test_abstain_without_prior(self):
        mask = np.zeros((8, 8), bool)
        self.assertIs(refine(object(), None, mask, None), mask)

    def test_neural_repair_requires_plausible_alternative(self):
        stem = Mock()
        model = stem.pair.length.model
        model.expected = np.array([54, 80])
        model.tolerance = 6
        model.intervals.return_value = [(0, 54, 80), (1, 54, 80)]
        scores = np.ones((2, 12))

        def crops(im, points, radius, angles, compact):
            return np.ones((2, angles.shape[1], 49, 106)), np.ones(
                (2, angles.shape[1], 49, 106, 2)
            )

        with (
            patch("normal_parts.site_retry_axis.locate", return_value=np.ones((2, 3))),
            patch("normal_parts.site_retry_axis.sample", side_effect=crops),
            patch("normal_parts.site_retry_axis.stemangle", return_value=scores),
            patch("normal_parts.site_retry_axis.lengths") as lengths,
        ):
            im = np.zeros((8, 8))
            lengths.side_effect = [np.array([[1, 80]]), np.ones((12, 2))]
            self.assertIsNone(review(stem, im))
            lengths.side_effect = [np.array([[1, 80]]), np.full((12, 2), 78)]
            self.assertEqual(review(stem, im)[0], "retry")
            np.testing.assert_array_equal(model.intervals.call_args.args[0], [78, 80])
            lengths.side_effect = [np.array([[36, 38]])]
            self.assertEqual(review(stem, im)[0], "short")
            lengths.side_effect = [np.array([[36, 54]])]
            self.assertIsNone(review(stem, im))

    def test_retry_cannot_overwrite_an_unrelated_alarm(self):
        old = np.ones((5, 5), bool)
        original = old.copy()
        original[0] = False
        inventory = Mock()
        inventory.dense = (None,)
        inventory.limits = (0, 0, 1)
        with (
            patch("normal_parts.site_retry_axis.review", return_value=("retry", ~old)),
            patch("normal_parts.extent_dense.observe", return_value=([0, 0, 0],)),
            patch("normal_parts.extent_dense.outline", return_value=original),
        ):
            self.assertIs(refine(object(), old, old, inventory), old)
            inventory.inspect.return_value = (None, original)
            self.assertFalse(refine(object(), old, original, inventory).any())

    def test_replay_protects_blanks_and_keeps_controls_separate(self):
        old = {"a": [10, 2, 4], "b": [10, 0, 0]}
        opts = {"retry": {"a": [10, 6, 9]}, "short": {"b": [10, 3, 5]}}
        self.assertEqual(revise(old, opts, "short"), old)
        self.assertEqual(revise(old, opts, "both"), {"a": [10, 6, 9], "b": [10, 0, 0]})
        opts["short"]["a"] = old["a"]
        with self.assertRaises(ValueError):
            revise(old, opts, "both")
