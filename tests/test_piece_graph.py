import unittest

import numpy as np
import torch

from piece_graph import (
    Compatibility,
    components,
    describe,
    edges,
    grouped_ranks,
    masks,
    within,
)


class PieceTests(unittest.TestCase):
    def test_adjacent_regions_weight_shared_edges(self):
        labels = np.array([[0, 1, 1], [0, 2, 1], [0, 2, 2]])
        ids, rows = describe(np.ones((3, 3, 8), "f"), labels)
        self.assertEqual(len(rows), 3)
        source, target = edges(ids)
        self.assertTrue(np.all(source != target))
        np.testing.assert_allclose(rows[0, 14:17], [0, 1 / 3, 2 / 3])
        self.assertEqual(len(source), 12)
        np.testing.assert_array_equal(components(labels), labels)

    def test_uniform_region_has_no_neighbors(self):
        _, rows = describe(np.ones((8, 8, 8), "f"), np.zeros((8, 8), int))
        self.assertEqual(rows.shape, (1, 46))
        np.testing.assert_array_equal(rows[0, 6:22], 0)
        self.assertTrue(np.isfinite(rows).all())

    def test_class_expansion_and_strict_threshold(self):
        labels = np.array([[1, 0, 1], [1, 0, 1]])
        ids, rows = describe(np.ones((2, 3, 8), "f"), labels)
        piece, shared = masks(ids, rows, np.array([1.0, 2.0, 1.0]), 1)
        self.assertEqual(piece.sum(), 2)
        np.testing.assert_array_equal(shared, labels == 1)

    def test_same_class_donors_include_singletons(self):
        x = torch.zeros(8, 46)
        ids = torch.tensor([0, 5, 0, 5, 6, 0, 3, 5])
        x[torch.arange(8), 38 + ids] = 1
        x[:, 4] = torch.arange(8).flip(0)
        order, start, size = grouped_ranks(x)
        i = torch.arange(8)
        for offset in [-1, 1, 1000]:
            j = within(i, torch.rand(8), start, size, torch.full_like(i, offset))
            torch.testing.assert_close(ids[order[i]], ids[order[j]])

    def test_geometry_control_has_no_access_to_neighbor_descriptors(self):
        x = torch.randn(6, 46)
        model = Compatibility(46, False)
        before = model(x)
        x[:, 6:22] += 100
        torch.testing.assert_close(model(x), before)

    def test_synthetic_swap_ties_get_half_credit(self):
        from unittest.mock import Mock

        from piece_graph_check import exchange_accuracy

        model = Mock()
        model.score.return_value = np.ones(10)
        values = np.zeros((10, 46), "f")
        self.assertEqual(exchange_accuracy(model, values), [0.5, 0.5])

    def test_training_is_repeatable_for_both_samplers(self):
        rng = np.random.default_rng(42)
        rows = [
            describe(
                rng.normal(size=(8, 8, 8)).astype("f"), rng.integers(8, size=(8, 8))
            )[1]
            for _ in range(3)
        ]
        for same in (True, False):
            a, b = [
                Compatibility.fit(rows, 7, True, steps=4, same_type=same)
                for _ in range(2)
            ]
            np.testing.assert_array_equal(a.score(rows[0]), b.score(rows[0]))
