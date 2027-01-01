import json
import unittest
from pathlib import Path

import numpy as np
import torch

from outline_correspondence import features, fit, pairs, review
from outline_transfer_report import audit


class CorrespondenceTests(unittest.TestCase):
    def test_features(self):
        rows = np.array([[4, 10, 3], [20, 8, 6]])
        torch.testing.assert_close(
            features(rows, True), torch.tensor([[0.75, 0.3], [0.75, 0.3]])
        )
        with self.assertRaises(ValueError):
            features(np.array([[4, 5, 6]]), True)

    def test_region_perturbations(self):
        image = np.zeros((80, 80, 3), "B")
        image[20:40, 10:30] = 255
        image[20:40, 32:52] = 255

        def generate():
            rng = np.random.default_rng(42)
            return np.array([r for _ in range(20) for r in pairs(image, rng)])

        rows = generate()
        np.testing.assert_array_equal(rows, generate())
        self.assertEqual(set(rows[:, 3]), {0, 1})
        self.assertTrue((rows[:, 2] > 0).all())
        first = fit(rows, 42, True, steps=5)
        second = fit(rows, 42, True, steps=5)
        x = features(rows[:, :3], True)
        torch.testing.assert_close(first(x), second(x))
        empty = np.zeros(image.shape[:2], bool)
        self.assertIs(review(first, None, image, empty, ~empty), empty)

    def test_transfer(self):
        for shift in (0.5, 1.0):
            scores = audit(shift)
            self.assertEqual(len(scores), 5)
            for values in scores.values():
                self.assertEqual(values.shape, (4, 3))
                self.assertTrue(((values >= 0) & (values <= 1)).all())

    def test_replays(self):
        for seed in (42, 7, 13, 29):
            rows = Path(f"outline_correspondence_{seed}.txt").read_text().splitlines()
            _, _, mode, rich, _, _, results = json.loads(rows[1])
            self.assertEqual((mode, rich), ("transfer", True))
            for keys, breakfast, overall, passed in results:
                self.assertEqual(
                    keys, ["structural_anomalies/" + k for k in ("010", "016", "024")]
                )
                self.assertEqual(breakfast[0], 92.80847)
                self.assertGreater(overall[1], 89.73)
                self.assertEqual(passed, 15)
