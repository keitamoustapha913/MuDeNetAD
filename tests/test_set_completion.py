import unittest

import numpy as np
import torch

from normal_parts.set_check import errors
from normal_parts.set_completion import SetCompletion, hide_one, unmatched


class SetTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(16)
        self.points = (
            np.array([[10, 10], [50, 20], [90, 15]]) + rng.normal(size=(100, 1, 2)) * 3
        )

    def test_removed_point_is_never_an_input(self):
        x, y = hide_one(self.points)
        changed = self.points.copy()
        changed[:, 1] = np.nan
        masked, _ = hide_one(changed)
        np.testing.assert_array_equal(x[1::3], masked[1::3])
        np.testing.assert_array_equal(y[1::3], self.points[:, 1])

    def test_matching_does_not_need_missing_index(self):
        centers = self.points[0]
        x, _ = hide_one(self.points[:1])
        np.testing.assert_array_equal(unmatched(x[:, ::-1], centers), centers)

    def test_translation_prediction_is_order_invariant_and_reproducible(self):
        before = torch.random.get_rng_state()
        net = SetCompletion.fit(self.points[:80], 42)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        x, _ = hide_one(self.points[80:])
        other = SetCompletion.fit(self.points[:80], 42)
        np.testing.assert_allclose(net.predict(x), other.predict(x[:, ::-1].copy()))
        result = errors(net, self.points[80:], self.points[:80].mean((0, 1)), 42)
        self.assertEqual(result["deletions"], 60)
        self.assertLess(result["network"], result["matching"] / 2)
        self.assertLess(result["network"], result["shuffled"])

    def test_presence_ignores_evidence_at_a_visible_neighbor(self):
        from normal_parts.set_presence import learn

        images = np.zeros((12, 96, 96, 3), dtype=np.uint8)
        images[:, 40:56, 12:28] = 220
        images[:, 40:56, 68:84] = 220
        points = np.tile([[20, 48], [76, 48]], (12, 1, 1))
        state = torch.random.get_rng_state()
        check = learn(images, points, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        removed = images[0].copy()
        removed[:, :48] = 0
        self.assertGreater(
            check(images[0], [[20, 48]], [[76, 48]])[0],
            check(removed, [[20, 48]], [[76, 48]])[0],
        )
