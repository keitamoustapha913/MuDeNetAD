import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from context_peer import Support
from context_peer_report import select
from context_peer_site import ratios, strength


class PeerTest(unittest.TestCase):
    def test_nearby(self):
        bank = torch.zeros(2, 5, 5, 2)
        bank[:, 2, 3] = 1
        view = torch.zeros(5, 5, 2)
        view[2, 2] = 1
        x = Support(bank).scores(view, view[:, :, 0].numpy() > 0)
        self.assertGreater(x[0], 0)
        self.assertEqual(x[1], 0)

    def test_disconnected(self):
        a = np.array([[3, 3, 0, 1.5]], "f")
        rule = SimpleNamespace(level=1, limit=2)
        np.testing.assert_array_equal(strength(a, rule), [[2, 2, 0, 0.25]])

    @patch("context_peer_site.maps")
    def test_nested_restrictions(self, maps):
        z = np.zeros((8, 8), "f")
        z[3, 3] = 2
        maps.side_effect = lambda *args: iter([z])
        ceilings = np.ones((2, 8, 8), "f")
        ceilings[0, 4, 4] = 3
        models = [(None, SimpleNamespace(level=0, limit=1))] * 2
        a, b, c, d = ratios(models, ceilings, z)
        self.assertTrue(np.all((b <= d) & (d <= c) & (c <= a)))
        self.assertGreater(c.max(), 1)
        self.assertLess(d.max(), 1)

    def test_disjoint_regions(self):
        rows = [
            [[1.5] * 4, [12, 3, 6], [12, 2, 3]],
            [[0.8] * 4, [12, 4, 9], [12, 1, 1]],
        ]
        self.assertEqual(select(rows, [2] * 4, 0, 1), [12, 3, 6])
        self.assertEqual(select(rows, [2] * 4, 4, 2), [12, 3, 4])
        self.assertIsNone(select(rows, [1] * 4, 6, 2))

    def test_score_ordering(self):
        from context_peer_report import data, dominance, results

        cases = list(dominance(data()[1]))
        self.assertEqual(len(cases), 1)
        p, k, healthy = cases[0]
        self.assertEqual((p, k), ("splicing_connectors", "structural_anomalies/019"))
        self.assertIn((p, "good/111"), healthy)
        self.assertEqual(len(healthy), 4)
        scores = {
            (method, mask): (hits, alarms)
            for method, mask, hits, alarms, *_ in results()
        }
        self.assertEqual(scores["initial", 1], (418, 48))
        self.assertEqual(scores["global", 1], (417, 8))
        self.assertEqual(scores["near_sum", 1], (418, 22))
