import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_dense_unexplained as edge


class UnexplainedTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((120, 180), bool)
        self.mask[50:70, 30:140] = True
        self.kernel = np.ones((7, 7), "B")

    def test_equal_ends_and_compact_shapes_have_no_direction(self):
        self.assertIsNone(edge.terminal(self.mask, self.mask, 14))
        self.mask[30:90, 30:100] = True
        self.assertIsNone(edge.terminal(self.mask, self.mask, 14))

    def test_broad_end_stays_on_material_in_either_direction(self):
        self.mask[40:80, 118:140] = True
        tip = edge.terminal(self.mask, self.mask, 14)
        self.assertTrue(tip[60, 130])
        self.assertFalse(tip[60, 70])
        self.assertFalse((tip & ~self.mask).any())
        other = self.mask[:, ::-1]
        np.testing.assert_array_equal(edge.terminal(other, other, 14), tip[:, ::-1])

    def test_missing_end_extends_beyond_shaft(self):
        self.mask[49:71, 30:42] = True
        tip = edge.terminal(self.mask, self.mask, 14)
        self.assertTrue(tip[60, 15])
        self.assertFalse(tip[60, 130])

    def test_rank_by_density_and_keep_at_most_two_groups(self):
        self.mask[10:30, 10:30] = True
        self.mask[98, 100] = True
        scores, labels, ids = edge.clusters(self.mask, self.kernel)
        self.assertEqual(len(ids), 2)
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(labels[60, 60], ids[0])
        self.assertEqual(len(edge.clusters(self.mask & False, self.kernel)[0]), 0)

    def test_threshold_uses_only_healthy_prefix_and_preserves_existing_mask(self):
        small = self.mask.copy()
        small[:, 65:] = False
        old = [self.mask & False, self.mask & False, self.mask.copy()]
        with patch.object(
            edge, "residual", side_effect=[small, small, self.mask]
        ) as detect:
            outputs = edge.compare(
                [self.mask] * 4,
                self.mask,
                np.zeros((4, 1, 2)),
                np.ones((4, 2, 7)),
                np.zeros((4, 2)),
                np.full((4, 2), 50),
                14,
                1,
                old,
            )
        self.assertEqual(detect.call_count, 3)
        for out in outputs.values():
            self.assertFalse(out[0].any())
            self.assertTrue(out[1].any())
            self.assertIs(out[2], old[2])
