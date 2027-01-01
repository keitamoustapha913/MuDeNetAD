import unittest

import numpy as np

from context_trial import dice, practice, select


class TrialTests(unittest.TestCase):
    def test_select(self):
        data = {
            "interior_mean_4": [20, 20, 0.96],
            "edge_mean_4": [20, 5, 0.25],
            "interior_mean_2": [20, 15, 0.61],
            "edge_mean_2": [20, 15, 0.62],
        }
        self.assertEqual(select(data), (0.61, "mean", 2))
        del data["edge_mean_2"]
        self.assertIsNone(select(data))

    def test_simulation(self):
        im = np.zeros((320, 400, 3), "uint8")
        im[40:280, 40:360] = 120
        for edge in (False, True):
            changed, target = practice(im, 10, np.random.default_rng(42), edge)
            self.assertTrue(target.any())
            np.testing.assert_array_equal(target, (im != changed).any(2))
            self.assertEqual(dice(target, target), 1.0)
        self.assertIsNone(practice(im * 0, 10, np.random.default_rng(42), False))

    def test_select_shared(self):
        from context_trial import stable_choice

        first = {"edge_mean_0": [5, 5, 0.9], "interior_mean_0": [5, 5, 0.8]}
        second = {"edge_mean_0": [5, 5, 0.7], "interior_mean_0": [5, 5, 0.9]}
        intact = {"mean": []}
        self.assertEqual(
            stable_choice([(first, intact), (second, intact)]), (0.7, "mean", 0)
        )
        self.assertIsNone(stable_choice([(first, intact), (second, {"mean": [1]})]))
        self.assertIsNone(stable_choice([(first, intact), ({}, intact)]))

    def test_penalty(self):
        from context_trial import penalized

        good = {"edge_mean_0": [60, 55, 0.8], "interior_mean_0": [60, 55, 0.9]}
        self.assertIsNotNone(penalized([(good, {"mean": [1]}, 60)]))
        self.assertIsNone(penalized([(good, {"mean": list(range(20))}, 60)]))
        small = {k: [5, 5, v[-1]] for k, v in good.items()}
        self.assertIsNone(penalized([(small, {"mean": []}, 5)]))

    def test_holdout_choice(self):
        from context_trial_report import choices

        active = {p: choice[1:] for p, _, choice in choices() if choice}
        self.assertEqual(active, {"screw_bag": ("mean", 2)})
