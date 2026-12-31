import itertools
import unittest

import numpy as np
import torch

from inventory_surface import log_count, novelty, peaks


class InventorySurfaceTest(unittest.TestCase):
    def test_inventory_marginal_matches_explicit_assignments(self):
        probs = torch.tensor(
            [[0.2, 0.7, 0.5, 0.1], [0.6, 0.6, 0.4, 0.3]], dtype=torch.float64
        )
        logits = torch.logit(probs)
        for k in range(5):
            expected = sum(
                torch.where(
                    torch.tensor(bits, dtype=torch.bool), probs, 1 - probs
                ).prod(1)
                for bits in itertools.product((0, 1), repeat=4)
                if sum(bits) == k
            )
            torch.testing.assert_close(log_count(logits, k).exp(), expected)
            torch.testing.assert_close(log_count(logits.flip(1), k).exp(), expected)

    def test_extreme_scores_preserve_gradients(self):
        x = torch.tensor([[500.0, 500.0, 500.0]], requires_grad=True)
        loss = -log_count(x, 1).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.min()), 0)
        with self.assertRaises(ValueError):
            log_count(x, 4)

    def test_type_excess_distinguishes_a_valid_patch_on_the_wrong_object(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(8, 32, 3)).astype("f")
        train[:4] += 10
        query = np.full((2, 1, 3), 10, "f")
        labels = np.arange(8) >= 4
        test = np.array([False, True])
        typed = novelty(train, query, labels, test)
        pooled = novelty(train, query, labels * 0, test * 0)
        self.assertLess(float(typed[0, 0]), float(pooled[0, 0]))
        self.assertGreater(float(typed[1, 0]), float(pooled[1, 0]))
        with self.assertRaises(ValueError):
            novelty(train, query, labels * 0, test)

    def test_peak_uses_selected_item_frame_and_surface_scale(self):
        frames = np.array([[[[3.0, 0, 10], [0, 6, 40]], [[6, 0, 50], [0, 3, 20]]]])
        values, points = peaks(
            np.array([[0, 1], [2, 4]]), np.array([[0, 0], [4, 6]]), frames
        )
        np.testing.assert_array_equal(values, [4])
        np.testing.assert_allclose(points, [[74, 28]])

    def test_smoothing_uses_only_spatial_neighbors_on_each_item(self):
        from inventory_windows import average

        coords = np.array([[10, 10], [10, 12], [30, 30]])
        scores = np.array([[9, 0, 0], [0, 0, 18]], dtype="f")
        np.testing.assert_array_equal(average(scores, coords, 1), scores)
        np.testing.assert_allclose(average(scores, coords, 3), [[1, 1, 0], [0, 0, 2]])
        with self.assertRaises(ValueError):
            average(scores, coords, 2)

    def test_location_and_threshold_are_measured_separately(self):
        from inventory_surface_check import measure

        frames = np.tile(np.eye(2, 3), (4, 1, 1, 1))
        truth = np.zeros((2, 4, 4), bool)
        truth[0, 0, 0] = True
        report = measure(
            np.array([[4], [5], [2], [6]]), np.array([[0, 0]]), frames, 1, 1, truth
        )
        self.assertEqual(report["top_hits"], [0])
        self.assertEqual(report["structural_alerts"], [1])
        self.assertEqual(report["good_alerts"], 1)
