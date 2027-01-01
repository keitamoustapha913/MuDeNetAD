import unittest

import numpy as np
import torch

from material_likelihood import Material, Rule, features, fit, strongest
from material_likelihood_report import compare
from material_ranking import ranked, standardize


class LikelihoodTests(unittest.TestCase):
    def test_disjoint_rings(self):
        image = np.zeros((80, 80, 3), "B")
        original = features(image)[10, 10]
        image[27:36, 27:36] = 255
        row = features(image)[10, 10]
        self.assertNotEqual(float(original[0]), float(row[0]))
        torch.testing.assert_close(original[6:], row[6:])

    def test_location_control_ignores_rings(self):
        bank = torch.linspace(0, 1, 400).reshape(20, 20)
        altered = bank.clone()
        altered[:, 6:18] += 1
        for context in (False, True):
            net = Material(bank, context)
            self.assertEqual(torch.equal(net(bank), net(altered)), not context)

    def test_training_repeatable_with_low_variance(self):
        bank = torch.ones(100, 20)
        rng = torch.get_rng_state()
        scores = [fit(bank, 42, True, steps=3)(bank) for _ in range(2)]
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(torch.isfinite(scores[0]).all())
        torch.testing.assert_close(*scores)

    def test_threshold_tie_and_candidates(self):
        held = np.zeros((4, 30, 30), "f")
        held[0, 2, 2] = 5
        rule = Rule(held)
        self.assertFalse(rule.predict(held[0], (30, 30)).any())
        plane = held[0].copy()
        plane[10:12, 10:12] = 1
        truth = plane == 1
        top, rank, hit = ranked(plane, rule, truth)
        self.assertEqual(top, [5, [4, 0, 1]])
        self.assertEqual(rank, 2)
        self.assertEqual(hit, [4, [4, 4, 4]])
        self.assertEqual(ranked(plane, rule, ~(plane > 0))[1], None)
        plane[10, 10] = 4
        np.testing.assert_array_equal(rule.predict(plane, truth.shape), truth)
        self.assertFalse(strongest(plane, 8, (30, 30))[1].any())

    def test_constant_scale(self):
        values = np.ones((5, 8, 7), "f")
        self.assertTrue(np.isfinite(standardize(values)(values)).all())

    def test_report_coverage_and_ranks(self):
        record = ["demo", 7, 3, [[0, 2]], [[1], [2]], {"defect": [[2, [4, 3, 6]]]}]
        expected = {"good/a": 0, "good/b": 0, "defect": 4}
        self.assertEqual(compare(record, expected, 0)[-1], {"defect": [60.0, 1, False]})
        with self.assertRaises(ValueError):
            compare(record, {"defect": 4}, 0)
