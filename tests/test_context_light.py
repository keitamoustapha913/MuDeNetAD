import unittest

import numpy as np

from context_core import bank
from context_edge import edges
from context_zoom import batch


class LightingTests(unittest.TestCase):
    def setUp(self):
        mask = np.zeros((17, 17), "uint8")
        mask[3:14, 3:14] = 1
        mask[6:11, 6:11] = 0
        self.data = (
            np.full((4, 80, 80), 50, "f"),
            np.stack([mask, mask]).astype("f") * 210,
            mask,
        )

    def test_same_targets(self):
        a, b = batch(self.data, np.random.default_rng(42))
        c, d = batch(
            self.data, np.random.default_rng(42), lighting=np.random.default_rng(2)
        )
        np.testing.assert_array_equal(b, d)
        np.testing.assert_array_equal(a[6:], c[6:])
        self.assertFalse(np.allclose(a[:6], c[:6]))

    def test_boundary(self):
        patterns = bank(self.data)
        self.assertTrue(patterns)
        for k, w, _ in patterns:
            self.assertAlmostEqual(k.sum(), 0, places=5)
            self.assertAlmostEqual(w.sum(), 1, places=5)
        for y, x, _ in edges(patterns):
            self.assertAlmostEqual(np.hypot(y, x).sum(), 1, places=5)
        self.data[2][6:11, 6:11] = 1
        self.assertFalse(bank(self.data))

    def test_learned_range(self):
        from context_reach import Reach

        model = Reach(None, [(2, 2), (2, 6), (6, 2)])
        mask = np.zeros((10, 10), bool)
        mask[3, 3] = True
        self.assertGreater(model.distance(mask), 0)
        self.assertLess(model.distance(np.roll(mask, 4, 0)), 0)
        self.assertIs(model.refine(None, mask), mask)

    def test_patch_invariance(self):
        from context_identity import normalize, patch

        im = np.arange(1024, dtype="f").reshape(32, 32)
        x = patch(im, (14, 14), 15)
        self.assertEqual(x.shape, (17, 17))
        batch = normalize(np.stack((x, x * 2 + 10)))
        np.testing.assert_allclose(batch[0], batch[1], atol=1e-5)

    def test_confirmed_controls(self):
        from context_light_report import compare

        for seed in (42, 7):
            scores = dict(compare(seed))
            prior = scores["previous"]
            revised = scores["results_inside"]
            self.assertEqual(revised[1], prior[1] + 1)
            for i in [0, 2, 3, 4]:
                self.assertEqual(revised[i], prior[i])
            self.assertGreater(revised[5], prior[5])

    def test_keep_existing(self):
        from context_identity import IdentityReview

        mask = np.eye(2, dtype=bool)
        self.assertIs(IdentityReview.refine(None, None, mask), mask)

    def test_independent_pairs(self):
        from context_light_report import compare

        for seed in (42, 7):
            scores = dict(compare(seed))
            self.assertEqual(scores["either_inner"], scores["either_extra2"])
            for i in (0, 2, 3, 4):
                self.assertEqual(scores["either_inner"][i], scores["previous"][i])
            self.assertEqual(scores["either_inner"][1], 29)
