import unittest

import numpy as np

from normal_parts.placed_mask import consistent, pose, profile, review


class PlacementTest(unittest.TestCase):
    def setUp(self):
        a = np.zeros((32, 32), bool)
        a[2:6, 2:25] = True
        b = np.zeros_like(a)
        b[20:25, 18:23] = True
        self.masks = [a, a, a, b, b, np.zeros_like(b)]
        self.features = [[5, -2]] * 3 + [[1, -4]] * 2 + [None]

    def test_selects_disjoint_confirmed_pair(self):
        a = self.masks[0]
        np.testing.assert_array_equal(
            review(self.masks, a, self.features, 3, lambda i: i == 4), self.masks[4]
        )
        self.assertIs(review(self.masks, a, self.features, 3, lambda i: False), a)

    def test_requires_misplaced_pair_and_independent_support(self):
        a = self.masks[0]
        self.features[:2] = [[5, 1]] * 2
        self.assertIs(review(self.masks, a, self.features, 3, lambda i: True), a)
        self.features[:2] = [[5, -2]] * 2
        self.masks[4] = np.zeros_like(a)
        self.assertIs(review(self.masks, a, self.features, 3, lambda i: True), a)

    def test_stability_is_strict(self):
        self.assertFalse(consistent((0, 0, 0)))
        self.assertFalse(consistent((3, 3, 2)))
        self.assertTrue(consistent((4, 4, 3)))

    def test_profile_is_independent_of_axis_direction(self):
        gray = np.random.default_rng(42).normal(size=(32, 32)).astype("f")
        center, axis, length, width = pose(self.masks[0])
        x = profile(gray, (center, axis, length, width))
        y = profile(gray, (center, -axis, length, width))
        np.testing.assert_allclose(x, y, atol=1e-5)

    def test_compressed_replay_matches_every_direct_group(self):
        from normal_parts.placement_results import (
            GROUPS,
            SEEDS,
            joint,
            replay,
            score,
            vote,
        )

        a, b = self.masks[0], self.masks[3]
        masks = np.stack([a] * 7 + [b] * 5)
        features = [[5, -2]] * 7 + [[1, -4]] * 5
        shift = {
            str(s): {"images": {"x": [3, 3, 3 if i % 2 else 1]}}
            for i, s in enumerate(SEEDS)
        }
        direct = []
        for g in GROUPS:
            prior = vote(masks[g])
            out = review(
                masks[g], prior, [features[i] for i in g], 3, lambda i, g=g: g[i] % 2
            )
            direct.append(score(out, b))
        record = {"data": {"x": [features, [direct[0], direct[-1]]]}, "aspect": 3}
        edits = replay({"x": joint(masks, b)}, {}, {}, shift, record)
        predicted = np.array([score(vote(masks[g]), b) for g in GROUPS])
        self.assertFalse(np.array_equal(predicted, direct))
        for ids, row in edits["x"]:
            predicted[ids] = row
        np.testing.assert_array_equal(predicted, direct)
