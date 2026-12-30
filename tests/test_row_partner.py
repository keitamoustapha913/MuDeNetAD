import unittest

import numpy as np

from normal_parts import path_quantiles
from normal_parts.row_partner import (
    association,
    conflict,
    corridor,
    fit,
    opening,
    ports,
    predict,
    separate,
)
from normal_parts.row_partner_results import compare


def example(i, j):
    centers = np.array([-10, 0, 10])
    pts = []
    for k in (i, j):
        a = np.zeros((3, 17, 20, 3), "B")
        a[k, :, 8:] = 240
        pts.append((centers, a))
    ends = np.array([[40, 55, 85], [160, 55, 85]])
    obs = (ends, [(centers[[i, j]] + 70, None)], None)
    return pts, obs


class TestRowPartner(unittest.TestCase):
    def test_learn_permuted_partners(self):
        pts, obs = zip(example(0, 2), example(1, 0), example(2, 1))
        mapping = association(pts, obs)
        net = fit(pts, obs, 42)
        for p in pts:
            self.assertIsNone(conflict(predict(net, p), mapping))
        margin, paths = conflict(predict(net, example(0, 0)[0]), mapping)
        self.assertGreater(margin, 0)
        self.assertEqual(paths, ((0, 2), (1, 0)))

    def test_ambiguous_pairs_are_rejected(self):
        pts, obs = zip(example(0, 2), example(0, 1))
        self.assertIsNone(association(pts, obs))
        self.assertIsNone(conflict([np.arange(3), np.arange(3)], {}))

    def test_bending_margin_expands_middle(self):
        pts, obs = example(0, 1)
        paths = ((0, 0), (1, 1))
        narrow = corridor(obs[0], pts, paths, [2, 2, 2])
        wide = corridor(obs[0], pts, paths, [2, 9, 2])
        self.assertTrue((~narrow | wide).all())
        self.assertEqual(wide[:, 40].sum(), narrow[:, 40].sum())
        self.assertGreater(wide[:, 100].sum(), narrow[:, 100].sum())
        self.assertFalse(wide[:, 161:].any())

    def test_compare_overrides_only_small_masks_in_expansion(self):
        base = {"small": (20, [(2, 3)]), "large": (20, [(6, 10)])}
        r = {
            "rate": 1,
            "pitch": 12,
            "pairs": 3,
            "42": {
                "limit": 1,
                "images": {k: [2, 20, [[7, 9], [10, 15]]] for k in base},
            },
        }
        r["42"]["outlines"] = {k: [[11, 16], [12, 17]] for k in base}
        r["42"]["conditional"] = {k: [3, [9, 15], [11, 14]] for k in base}
        rows = compare(base, r, 42)
        self.assertEqual(rows["small"][1][4], [10, 15])
        self.assertEqual(rows["large"][1][4], (6, 10))
        self.assertEqual(rows["small"][1][1], (2, 3))
        self.assertEqual(compare(base, None, 42)["small"][1], [(2, 3)] * 9)

    def test_learn_opening_from_permuted_color_intervals(self):
        for lo in (22, 30):
            pts, obs = example(0, 1)
            views = []
            for j in (0, 1):
                signal = np.zeros((100, 64), "f")
                signal[40 + j * 10 - 3 : 40 + j * 10 + 4, lo : lo + 6] = 120
                views.append(
                    (
                        signal,
                        40,
                        np.array([40 + 120 * j, 70]),
                        np.array([1 - 2 * j, 0]),
                        np.array([0, 1]),
                    )
                )
            interval = opening([pts], [obs], [views], (10, 0, 20, 55))
            self.assertEqual(interval, [lo - 32, lo + 5 - 32])
            mask = ports(views, pts, ((0, 0), (1, 1)), interval, 10)
            self.assertTrue(mask[60, 40 + lo - 32])
            self.assertFalse(mask[80].any())

    def test_paths_retain_observed_material_between_alternatives(self):
        pts, obs = example(0, 2)
        strip = np.zeros((160, 109), bool)
        strip[70, 50] = True
        mask = separate((*obs[:2], strip), pts, ((0, 0), (2, 2)), [2, 3, 2])
        self.assertTrue(mask[70, 96])
        self.assertFalse(mask[70, 97])
        self.assertTrue(mask[60, 97] and mask[80, 97])

    def test_signed_limits_and_reflection(self):
        counts = np.full(32, 4)
        indices = np.zeros(32, int)
        values = np.linspace(2, 5, 32)[:, None] * np.ones((1, 17))
        model = path_quantiles.fit(counts, indices, values, 42, steps=300)
        upper = path_quantiles.limits(model, 4, 0)
        lower = path_quantiles.limits(model, 4, 3)
        self.assertTrue((upper[0] <= upper[1]).all())
        self.assertGreater(upper.mean(), 2)
        self.assertLess(lower.mean(), -2)

    def test_asymmetric_path_bounds(self):
        pts, obs = example(0, 2)
        strip = np.zeros((160, 109), bool)
        bounds = np.ones((2, 17)) * np.array([[2], [5]])
        mask = path_quantiles.outline((*obs[:2], strip), pts, [(0, 0)], [bounds])
        self.assertTrue(mask[63, 90])
        self.assertFalse(mask[58, 90])
        self.assertFalse(mask[66, 90])
