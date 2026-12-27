import unittest

import numpy as np

from normal_parts.peak_set import SCALES, analyze, choose, discover


class PeakSetTest(unittest.TestCase):
    def test_constant_photos_have_no_signal(self):
        images = [np.zeros((128, 128, 3), "uint8")] * 3
        self.assertEqual(discover(images).separation, 0)

    def test_selects_population_by_gap(self):
        scores = np.ones((len(SCALES), 20, 9, 3))
        scores[3, :, :5, 0] = 4
        scores[3, 0, :, 0] = 1
        p = choose(scores)
        self.assertEqual((p.radius, p.count), (SCALES[3], 5))
        self.assertTrue(1 < p.cutoff < 4)

    def test_learn_count_without_order(self):
        rng = np.random.default_rng(42)
        x = np.stack([rng.permutation([-1, -1, 1, 1]) for _ in range(80)])[
            :, :, None
        ].astype("f")
        x = np.repeat(x, 12, -1)
        _, expected, agree = analyze(x[:64], x[64:], 42)
        self.assertEqual(expected, 2)
        self.assertEqual(agree, 1.0)

    def test_validation_rejects_unstable_or_shuffled_split(self):
        from normal_parts.peak_set import qualifies

        info = {
            "separation": 1.2,
            "validation": 1,
            "count": 4,
            "learn42": [2, 1],
            "shuffle42": [2, 0.5],
        }
        self.assertTrue(qualifies(info, 42))
        info["shuffle42"] = [2, 1]
        self.assertFalse(qualifies(info, 42))
        info.update(shuffle42=[2, 0.5], learn42=[2, 0.8])
        self.assertFalse(qualifies(info, 42))

    def test_swap_with_same_total_marks_missing_region(self):
        from normal_parts.peak_set import Population, outline

        pop = Population(1, 4, 1, 1.2)
        region = np.ones((20, 20), bool)
        peaks = np.array([[2, 3, 3], [2, 5, 5], [2, 7, 7], [2, 9, 9]])
        args = (pop, region, peaks, np.ones(4, bool))
        self.assertFalse(outline(*args).any())
        self.assertFalse(outline(*args, np.array([0, 1, 0, 1]), 2, True).any())
        self.assertTrue(outline(*args, np.array([0, 1, 1, 1]), 2, True).all())
