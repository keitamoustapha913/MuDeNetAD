import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_annulus import Annulus, AnnulusReview, rank, select


class AnnulusTests(unittest.TestCase):
    def test_require_two_dark_centers(self):
        image = np.zeros((80, 100, 3), "B")
        m = Annulus()
        m.observe = lambda _: [(5, np.array([25, 40, 7]), np.array([65, 40, 7]))] * 3
        m.limit = np.ones(3)
        m.level = 90
        options = dict(m.options(image))
        self.assertIn(select(0, options), options)
        self.assertIsNone(select(1, options))
        image[36:45, 61:70] = 140
        self.assertIsNone(select(0, dict(m.options(image))))

    def test_blank_scene(self):
        image = np.zeros((80, 100), "B")
        self.assertEqual(rank(image, image == 0, 12), [])

    def test_preserve_existing(self):
        prior = SimpleNamespace(predict=lambda x: x)
        mask = np.eye(2, dtype=bool)
        self.assertIs(AnnulusReview(prior, object()).predict(mask), mask)

    def test_only_one_changed_bag(self):
        from normal_parts.shared_annulus_report import apply, data, report

        for seed in (42, 7):
            b, p, r = data(seed)
            chosen = apply(b, p, r, select)
            changes = [k for k, v in chosen[p].items() if v != b[p][k]]
            self.assertEqual(changes, ["structural_anomalies/068"])
            self.assertEqual(chosen[p][changes[0]], [4985, 4538, 4950])
            self.assertEqual(report(chosen)["passed"], 14)
