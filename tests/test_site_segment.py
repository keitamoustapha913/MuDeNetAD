import unittest

import numpy as np

from normal_parts.site_agreement import Agreement
from normal_parts.site_segment import calibrate, exchange, fit, masks, samples, scores


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.bank = self.rng.normal(size=(24, 8, 8, 6)).astype("f")
        self.val = self.rng.normal(size=(4, 8, 8, 6)).astype("f")

    def test_masks_match_descriptors(self):
        a, b = self.val[:2]
        for move in [False, True]:
            edited, m = exchange(a, b, self.rng, move)
            self.assertTrue(m.any())
            np.testing.assert_array_equal(edited[~m], a[~m])
            self.assertTrue(np.all(edited[m] != a[m]))
            self.assertEqual(np.array_equal(edited[m], b[m]), not move)

    def test_pairs_and_training(self):
        model = Agreement(self.bank)
        data = samples(model, self.val)
        clean, x, y = data
        np.testing.assert_array_equal(clean, x[:4].numpy())
        self.assertFalse(y[:4].any())
        self.assertTrue(y[4:].flatten(1).any(1).all())
        with self.assertRaises(ValueError):
            samples(model, self.val[:1])
        nets = [
            (fit([data], 7, steps=4, local=local), local) for local in (True, False)
        ]
        a = scores(clean, nets)
        changed = clean.copy()
        changed[:, 1:] += 5
        b = scores(changed, nets)
        np.testing.assert_array_equal(a[:, 2], b[:, 2])
        self.assertFalse(np.array_equal(a[:, 3], b[:, 3]))
        self.assertEqual(a.shape, (4, 4, 8, 8))

    def test_gate_and_pixel_limits_are_independent(self):
        clean = np.zeros((20, 2, 16, 16), "f")
        clean[:, 0, 0, 0] = 4
        limits = calibrate(clean)
        s = np.zeros((2, 16, 16), "f")
        s[0] = 3
        s[1, :2, :2] = 1
        first, second = masks(s, limits, (64, 80))
        self.assertFalse(first.any())
        self.assertTrue(second.any())
        self.assertFalse(second[-1, -1])
        self.assertEqual(second.shape, (64, 80))

    def test_grid_bound_matches_exhaustive_search_with_unequal_cells(self):
        from normal_parts.site_grid_ceiling import best

        m = self.rng.random((5, 7)) < 0.4
        labels = (np.arange(5)[:, None] >= 2) * 2 + (np.arange(7)[None, :] >= 3)
        scores = []
        for code in range(16):
            pred = (code & (1 << labels)) > 0
            scores.append(200 * (pred & m).sum() / (pred.sum() + m.sum()))
        self.assertAlmostEqual(best(m, 2), max(scores))
        with self.assertRaises(ValueError):
            best(np.zeros_like(m), 2)

    def test_broad_score_can_fire_below_peak(self):
        from normal_parts.site_segment_extent import Extent, strength

        ref = np.zeros((20, 1, 16, 16), "f")
        ref[:, 0, 0, 0] = 4
        profile = Extent(ref)
        s = np.ones((1, 16, 16), "f")
        self.assertLess(strength(s, 0)[0], calibrate(ref)[0][0])
        field, bounds = profile.apply(s)
        self.assertTrue(next(masks(field, bounds, (16, 16))).all())
        self.assertFalse(next(masks(*profile.apply(ref[0]), (16, 16))).any())

    def test_location_scale_is_finite_for_constant_maps(self):
        from normal_parts.site_segment_extent import Extent

        clean = np.ones((8, 2, 16, 16), "f")
        profile = Extent(clean, standardize=True)
        self.assertTrue(np.isfinite(profile.score(profile.normalize(clean))).all())
