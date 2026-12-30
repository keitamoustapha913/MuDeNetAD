import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_item_layers as layers


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.poses = np.tile([0, 0, 0, -2, 2, 10, 10, 5], (4, 1)).astype("f")

    def decide(self, scores):
        return layers.decide(self.poses, np.array(scores), 3, (24, 24))

    def test_strict_limit_and_majority(self):
        self.assertEqual(self.decide([3, 1, 1, 1]), (None, None))
        peak, joint = self.decide([4, 1, 0, -1])
        self.assertTrue(peak.any())
        self.assertIsNone(joint)
        peak, joint = self.decide([4, 1, 1, -1])
        np.testing.assert_array_equal(peak, joint)

    def test_votes_from_different_items_do_not_combine(self):
        self.poses[2:, 5] += 4
        self.assertIsNone(self.decide([4, 2, 2, 2])[1])

    def test_strength_is_replaced_with_learned_radius(self):
        points = np.array([[10.0, 9.0, 200.0], [20.0, 20.0, 150.0]])
        items = layers.Items(np.ones((4, 4), bool), (2, 3), 6)
        with patch.object(layers.context, "centers", return_value=points):
            (rows,) = items.components(None)
        np.testing.assert_array_equal(rows[:, 2], [6, 6])
        np.testing.assert_array_equal(points[:, 2], [200, 150])
