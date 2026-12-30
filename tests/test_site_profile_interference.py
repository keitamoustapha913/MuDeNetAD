import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_profile_interference as review
from normal_parts import site_profile_views as views


class InterferenceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((192, 256, 3), "B")
        self.image[20:35, 65:80] = 255
        y, x = np.mgrid[:49, :106]
        grid = np.stack((x, y), axis=-1).astype("f")
        self.record = (None, np.array([70, 86]), np.stack([grid, grid]))
        self.points = np.array([[70, 24, 0.9], [135, 135, 0.1]])
        self.expected = np.array([58, 86])

    def measure(self):
        return review.remeasure(
            self.image,
            self.record,
            self.points,
            0.5,
            10,
            (None, None, None, 19),
            self.expected,
        )

    def test_only_competing_component_is_hidden(self):
        with patch.object(review.dense, "measure", return_value=[42]) as measure:
            rec = self.measure()
        np.testing.assert_array_equal(rec[1], [42, 86])
        np.testing.assert_array_equal(self.record[1], [70, 86])
        self.assertEqual(measure.call_args.args[1][0, 24, 70], 0)
        self.assertEqual(self.image[24, 70, 0], 255)

    def test_abstain_without_confident_neighbor_or_intermediate_length(self):
        self.points[1, 2] = 0.6
        self.assertIsNone(self.measure())
        self.points[1, 2] = 0.1
        self.points[0, 0] = 90
        self.assertIsNone(self.measure())
        self.points[0, 0] = 58
        self.record[1][0] = 58
        self.assertIsNone(self.measure())

    def test_revision_resolves_tie_without_altering_other_vote_controls(self):
        original = np.zeros((4, 4), bool)
        new = ~original
        result = (np.zeros((2, 1), bool),)
        comparisons = [([original, original], 2)] * 2
        with patch(
            "normal_parts.site_template_completion.masks",
            return_value=[(original, original), (new, original)],
        ):
            a, b = views.combined(
                result, 0, comparisons, original.shape, revisions={0: new, 1: original}
            )
            self.assertIs(a[4], new)
            self.assertIs(a[5], original)
            self.assertIs(a[1], original)
            self.assertIs(b[4], new)

    def test_single_vote_cannot_activate_revision(self):
        original = np.zeros((4, 4), bool)
        with patch(
            "normal_parts.site_template_completion.masks",
            return_value=[(original, original)],
        ):
            (group,) = views.combined(
                (np.zeros((1, 1), bool),),
                0,
                [([original, original], 1)],
                original.shape,
                revisions={0: ~original},
            )
        self.assertIs(group[4], original)
