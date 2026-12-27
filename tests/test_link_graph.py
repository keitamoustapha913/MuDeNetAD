import unittest

import numpy as np
import torch

from normal_parts.link_check import shuffled
from normal_parts.link_graph import Graph, decorrelate, learn, reliable_fields


class LinkGraphTest(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(80, 10, (32, 5, 5, 2)).astype("f")

    def test_target_never_predicts_itself(self):
        g = Graph.fit(self.x, k=4, gap=1)
        z = g.normalize(self.x)
        weights = torch.ones_like(g.signs)
        expected = g.predict(z, weights)
        z.reshape(-1, 5, 5, 2)[:, 1:4, 1:4] = 1000
        actual = g.predict(z, weights)
        torch.testing.assert_close(actual[:, 24:26], expected[:, 24:26])

    def test_anticorrelation(self):
        self.x[:, 4, 4, 0] = 160 - self.x[:, 0, 0, 0]
        g = Graph.fit(self.x, k=1)
        self.assertEqual(g.sources[0].item(), 48)
        self.assertEqual(g.signs[0].item(), -1)
        z = g.normalize(self.x)
        torch.testing.assert_close(
            g.predict(z, torch.ones_like(g.signs))[:, 0], z[:, 0]
        )

    def test_shuffle_preserves_local_vectors(self):
        broken = shuffled(self.x)
        for i in range(5):
            for j in range(5):
                self.assertCountEqual(
                    map(tuple, self.x[:, i, j]), map(tuple, broken[:, i, j])
                )
        self.assertFalse(np.array_equal(self.x, broken))

    def test_deterministic_learning_and_neighbor_order(self):
        g = Graph.fit(self.x, k=3)
        sets = [(g, g.normalize(self.x))]
        a, b = [learn(sets, 42, steps=4) for _ in range(2)]
        torch.testing.assert_close(a(g.edges), b(g.edges))
        torch.testing.assert_close(a(g.edges.flip(1)), a(g.edges).flip(1))

    def test_invalid_gap(self):
        with self.assertRaises(ValueError):
            Graph.fit(self.x, k=3, gap=4)

    def test_whitening_uses_only_reference(self):
        ref, a = decorrelate(self.x, self.x[:3])
        other, b = decorrelate(self.x, self.x[:4] * 2)
        torch.testing.assert_close(ref, other)
        torch.testing.assert_close(a, ref[:3])
        self.assertTrue(b.isfinite().all())

    def test_whitening_constant_field(self):
        ref, q = decorrelate(self.x * 0, self.x)
        self.assertTrue((ref == 0).all())
        torch.testing.assert_close(q, torch.from_numpy(self.x))

    def test_validation_gain_excludes_each_photo(self):
        x = torch.tensor([1.0, 2.0, 3.0, 5.0]).view(-1, 1, 1, 1)
        e = torch.tensor([2.0, 1.0, 1.0, 4.0]).view_as(x)
        peaks, field = reliable_fields(x, e, 3)
        self.assertAlmostEqual(peaks[0], 4 * (1 - 1 / 6.5))
        self.assertAlmostEqual(field.item(), 8 * (1 - 2 / (14 / 3)), places=5)
        e[-1] = 0
        self.assertEqual(peaks, reliable_fields(x, e, 3)[0])

    def test_uninformative_links_get_zero_weight(self):
        x = torch.ones((4, 2, 2, 1))
        peaks, field = reliable_fields(x, 2 * x, 3)
        self.assertEqual(peaks, [0, 0, 0])
        self.assertFalse(field.any())

    def test_graph_transfer_beats_fixed_average_on_normal_validation(self):
        import json
        from pathlib import Path

        from normal_parts.link_results import summarize

        rows = json.loads(Path("normal_parts_link_graph_results.json").read_text())
        self.assertEqual(len(list(summarize(rows))), 30)
        for group in rows.values():
            for method in ("near42", "near7", "transfer"):
                self.assertLess(group[method]["mse"], group["average"]["mse"])
            for seed in ("42", "7"):
                self.assertLess(
                    group["near" + seed]["mse"], group["broken" + seed]["mse"]
                )
