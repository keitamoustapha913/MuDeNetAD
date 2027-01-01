import unittest
from types import SimpleNamespace

import numpy as np

from context_surplus import outline, sample
from context_surplus_report import results, verify


class SurplusTests(unittest.TestCase):
    def test_alignment(self):
        im = np.zeros((90, 90, 3), np.uint8)
        im[36:55, 27:55] = 200
        center = np.array([45, 45])
        horizontal = (850, 40, 20, center, np.array([1.0, 0.0]), [])
        vertical = (850, 40, 20, center, np.array([0.0, 1.0]), [])
        a = sample(im, [horizontal], 10)
        b = sample(im.transpose(1, 0, 2), [vertical], 10)
        np.testing.assert_allclose(a, b)
        space = SimpleNamespace(avg=np.zeros((90, 90)), cut=30)
        box, bright = outline(im, space, horizontal)
        np.testing.assert_array_equal(bright, im[:, :, 0] > 0)
        self.assertTrue(box[45, 60])
        self.assertFalse(bright[45, 60])

    def test_invalid_subset(self):
        with self.assertRaises(ValueError):
            verify(
                {"net": {"x": [5, 4, 5]}, "net_bright": {"x": [5, 2, 4]}}, {"net": 1}
            )

    def test_routes(self):
        rows = list(results())
        self.assertEqual(len([r for r in rows if r[1] == "abstain"]), 4)
        self.assertEqual(sum(len(r) == 6 for r in rows), 64)

    def test_assignment(self):
        from context_surplus_roles import choose

        d = np.array([[0.4, 2], [0.1, 2], [2, 0.2]])
        np.testing.assert_array_equal(choose(d, "mixed"), [True, True, False])
        d[0, 0] = 1.5
        np.testing.assert_array_equal(choose(d, "mixed"), [True, False, False])
        np.testing.assert_array_equal(choose(d, "repeat"), [True, True, False])
        with self.assertRaises(ValueError):
            choose(d, "invalid")

    def test_roles(self):
        from context_surplus_report import roles

        self.assertEqual(len(list(roles())), 240)

    def test_distance_excludes_self_and_other_roles(self):
        import torch

        from context_surplus_roles import RoleReview

        model = RoleReview()
        model.reference = torch.arange(6, dtype=torch.float32).repeat(2).reshape(-1, 1)
        model.identities = np.repeat([0, 1], 6)
        d = model.distance(model.reference, model.identities, True)
        np.testing.assert_allclose(d[[0, 6]], [3.0, 3.0])
        prior = np.eye(5, dtype=bool)
        self.assertIs(model.refine(None, prior), prior)

    def test_mixed_gains(self):
        from context_surplus_report import baseline, roles, summary

        rows = [r for r in roles() if r[3] == "neural_mixed"]
        self.assertEqual(len(rows), 8)
        for pair, seed, third, _, after, _ in rows:
            before = summary(baseline(pair, seed, third))
            self.assertEqual([after[i] - before[i] for i in range(3)], [9, 7, 0])
            self.assertEqual(after[2], 0)
            for i in (3, 4, 5, 6, 7):
                self.assertGreater(after[i], before[i])
