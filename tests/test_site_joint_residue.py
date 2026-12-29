import unittest

import numpy as np

from normal_parts import site_joint_residue as jr


class JointResidueTests(unittest.TestCase):
    def setUp(self):
        self.masks = np.zeros((3, 2, 24, 24), "B")
        self.masks[0, :, :8, :8] = 1
        self.masks[1, :, :8, :8] = 1
        self.masks[2, :, 12:, 12:] = 1
        self.ends = np.array([5, 12, 12])
        self.expected = np.array([5, 12])
        self.scores = np.array([3, 2.9, 2.5])

    def test_selects_distinct_regions_despite_lower_confidence(self):
        pair = jr.assign(self.scores, self.ends, self.masks, self.expected)
        self.assertEqual(pair, (0, 2))
        baseline = jr.independent(
            self.ends, self.masks, np.zeros((24, 24), "B"), self.expected
        )
        self.assertFalse(baseline[18, 18])

    def test_candidate_order_does_not_determine_assignment(self):
        order = np.array([2, 0, 1])
        pair = jr.assign(
            self.scores[order], self.ends[order], self.masks[order], self.expected
        )
        self.assertEqual(tuple(order[list(pair)]), (0, 2))

    def test_spare_detection_needs_compatible_length_and_overlap(self):
        mask = self.masks[1, 1, ::2, ::2] > 0
        args = ((0, 2), self.ends, self.masks, (self.expected, 1))
        np.testing.assert_array_equal(jr.duplicate(mask, *args), self.masks[2, 1])
        self.assertIsNone(jr.duplicate(~mask, *args))
        self.ends[1] = 20
        self.assertIsNone(jr.duplicate(mask, *args))

    def test_calibration_ties_abstain(self):
        self.assertEqual(jr.outlines((24, 24), (5, 7), (5, None), (7, None), None), {})

    def test_counterpart_does_not_mutate_control(self):
        mask = self.masks[0, 0, ::2, ::2] > 0
        extra = self.masks[2, 1] > 0
        out = jr.outlines((24, 24), (1, 1), (0, None), (16, mask), extra)
        self.assertTrue(out["duplicate"][15, 15])
        self.assertFalse(out["joint"][15, 15])
        self.assertFalse(out["convex"][15, 15])

    def test_unqualified_collections_keep_every_count(self):
        rows = [(False, True, 10, 12, 5)]
        self.assertEqual(
            jr.extend(None, {42: {"expanded": rows}}, {}),
            {42: dict.fromkeys(jr.METHODS, rows)},
        )
