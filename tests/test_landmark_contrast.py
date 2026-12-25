import unittest

import numpy as np
import torch

from normal_parts.context_views import observe
from normal_parts.landmark_contrast import Pairing, evidence, score
from normal_parts.landmark_contrast_results import replay


class ContrastTest(unittest.TestCase):
    def test_permutation_minimum_and_ties(self):
        from normal_parts.landmark_contrast import passes, permutation_counts

        sims = torch.stack([torch.eye(20), torch.ones(20, 20)])
        counts = permutation_counts(sims)
        self.assertEqual(counts.tolist(), [0, 999])
        self.assertEqual(passes(counts).tolist(), [True, False])
        self.assertEqual(passes(torch.tensor([24, 25])).tolist(), [True, False])

    def test_patch_excluded_from_context(self):
        image = np.zeros((80, 80, 3), np.uint8)
        points = np.array([[20, 30], [50, 60]])
        a, b = observe(image, points, 5)
        image[25:35, 15:25] = 255
        c, d = observe(image, points, 5)
        np.testing.assert_array_equal(b, d)
        self.assertFalse(np.array_equal(a, c))

    def test_swap_breaks_same_slot_match(self):
        matrix = torch.stack([torch.eye(4), torch.ones(4, 4)])
        active, gain = evidence(matrix)
        self.assertEqual(active.tolist(), [True, False])
        torch.testing.assert_close(gain[0], torch.ones(4))
        net = lambda x, y: torch.stack([x @ y.T, torch.ones(len(x), len(y))])
        x = torch.eye(4)
        _, flags = score(net, (x, x), (x, x.roll(1, 0)))
        self.assertTrue(flags[:, 0].all())
        self.assertFalse(flags[:, 1].any())

    def test_fit_deterministic(self):
        x = torch.randn(24, 2, 4)
        y = torch.randn(24, 3)
        a = Pairing.fit(x, y, 7, steps=4)
        b = Pairing.fit(x, y, 7, steps=4)
        torch.testing.assert_close(a(x, y), b(x, y))

    def test_replay_preserves_previous_masks(self):
        base = {
            "count": 1,
            "images": {"good/0": [0, {}], "logical_anomalies/0": [8, {}]},
        }
        context = {
            "brier": [[0.0, 0.0], [0.0, 0.0]],
            "counts": [1, 1],
            "images": {"logical_anomalies/0": [8, 4, 5]},
        }
        r = {"gain": [[1.0, 1.0]], "images": {"logical_anomalies/0": [8, 8, 8]}}
        record = {"paired": r, "shuffled": {"gain": [[0.0, 0.0]], "images": {}}}
        _, rows = replay(record, base, context)
        self.assertEqual(rows["paired_joint"], rows["prior"])
        r["gain"] = [[0.0, 0.0]]
        with self.assertRaises(ValueError):
            replay(record, base, context)
