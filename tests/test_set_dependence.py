import unittest

import numpy as np
import torch

from set_dependence import appearance, assess, dependence, fit, radius, shuffled


class DependenceTest(unittest.TestCase):
    def test_exact_conservation_and_synchrony(self):
        a = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype="f")
        b = np.array([[0] * 3, [1] * 3] * 2, dtype="f")
        scores = assess(np.stack([a, b], -1))
        self.assertAlmostEqual(scores["conservation"], 1)
        self.assertAlmostEqual(scores["synchrony"], 1)
        self.assertEqual(scores["frequencies"], [0, 0, 4, 0])
        self.assertTrue(torch.equal(dependence(torch.ones(8, 3, 2)), torch.zeros(2)))

    def test_permutation_and_regrouping(self):
        generator = np.random.default_rng(42)
        samples = generator.normal(size=(50, 5, 4)).astype("f")
        permuted = np.stack([generator.permutation(x) for x in samples])
        torch.testing.assert_close(
            dependence(torch.tensor(samples)), dependence(torch.tensor(permuted))
        )
        mixed = shuffled(samples, 42)
        np.testing.assert_array_equal(
            np.sort(mixed.reshape(-1, 4), axis=0),
            np.sort(samples.reshape(-1, 4), axis=0),
        )

    def test_recovers_both_latent_features_without_counts(self):
        rng = np.random.default_rng(7)
        xyz = rng.normal(size=(240, 4, 5)).astype("f") * 0.1
        xyz[:, :, 1] += rng.choice([-1, 1], (240, 1))
        xyz[np.arange(240), rng.integers(4, size=240), 0] += 2
        state = torch.get_rng_state()
        learned = fit(xyz[:180], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        result = assess(learned(xyz[180:]))
        self.assertGreater(result["conservation"], 0.96)
        self.assertGreater(result["synchrony"], 0.96)
        self.assertEqual(max(result["frequencies"][1], result["frequencies"][3]), 60)

    def test_appearance_tracks_centers_without_coordinates(self):
        image = np.zeros((80, 80, 3), "B")
        image[10:31, 10:31] = 255
        points = np.array([[20, 20], [60, 60]])
        self.assertEqual(radius(points[None]), 28)
        a = appearance(image, points, 10)
        np.testing.assert_array_equal(a[::-1], appearance(image, points[::-1], 10))
        self.assertFalse(np.array_equal(a[0], a[1]))
