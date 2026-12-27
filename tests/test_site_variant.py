import unittest

import numpy as np

from normal_parts.site_variant import discover, fit, predict, relevance
from normal_parts.site_variant_results import apply


class VariantTest(unittest.TestCase):
    def test_discovers_balanced_modes_and_competing_evidence(self):
        rng = np.random.default_rng(42)
        train = rng.uniform(0, 5, (60, 12, 12, 3)).astype("f")
        for i in range(3):
            train[20 * i : 20 * (i + 1), :10, :, i] += 200
        quality, labels = discover(train)
        self.assertGreater(quality, 0.9)
        np.testing.assert_array_equal(np.bincount(labels), [20] * 3)
        w = relevance(train, labels)
        self.assertGreater(w[0, 0], 0.9)
        self.assertLess(w[-1, 0], 0.05)
        query = train[:2].copy()
        query[1, :5] = train[23, :5]
        net = fit(train, labels, 7, steps=80)
        scores, maps = predict(net, train, labels, query)
        self.assertGreater(scores[1, 1], scores[0, 1] + 0.25)
        self.assertEqual(maps.shape, (2, 3, 12, 12))

    def test_weak_groups_abstain_and_existing_masks_survive(self):
        rows = {"x": {"a": [10, 0, 0], "b": [10, 1, 1]}}
        rec = {
            "n": 2,
            "quality": 0.2,
            "keys": ["a", "b"],
            "scores": {"7": [[0], [1], [2], [3]]},
            "images": {k: {"appearance7": [5, 8]} for k in "ab"},
        }
        args = rows, {"x": rec}, "7", 0, "appearance"
        self.assertEqual(apply(*args), rows)
        rec["quality"] = 0.8
        self.assertEqual(apply(*args)["x"], {"a": [10, 5, 8], "b": [10, 1, 1]})

    def test_patch_votes_distinguish_mixed_normal_views(self):
        from normal_parts.site_vote import fit as fit_vote
        from normal_parts.site_vote import predict as predict_vote

        train = np.zeros((20, 32, 32, 9), dtype="f")
        labels = np.repeat([0, 1], 10)
        train[:10, :, :, 0] = 200
        train[10:, :, :, 1] = 200
        net = fit_vote(train, labels, 42, steps=25)
        q = train[:2].copy()
        q[1, :16] = train[12, :16]
        scores, maps = predict_vote(net, train, labels, q)
        self.assertGreater(scores[1, 0], scores[0, 0] + 0.2)
        self.assertEqual(maps.shape, (2, 3, 32, 32))
