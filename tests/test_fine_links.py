import unittest

import numpy as np
import torch

from fine_context import FineContext
from fine_context_audit import check_growth
from fine_links import BoundaryNet, edge_loss, expand, regions
from fine_links_check import masks


class FineLinkTests(unittest.TestCase):
    def test_training_control_matches_earlier_detector(self):
        data = np.random.default_rng(42).integers(
            256, size=(5, 25, 26, 3), dtype=np.uint8
        )
        original = FineContext.fit(data, 7, steps=4, negatives="hard")
        control = BoundaryNet.fit(data, 7, steps=4, weight=0)
        np.testing.assert_array_equal(original.fields(data), control.fields(data))

    def test_direction_and_missing_edges(self):
        truth = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]]])
        logits = torch.zeros((1, 2, 2, 2), requires_grad=True)
        edge_loss(logits, truth).backward()
        self.assertTrue((logits.grad[0, 0, :, 0] < 0).all())
        self.assertTrue((logits.grad[0, 1, 0, :] > 0).all())
        self.assertEqual(torch.count_nonzero(logits.grad).item(), 4)

    def test_closed_and_open_boundaries(self):
        x = np.ones((4, 5), "f")
        x[0, 0] = 4
        edges = np.zeros((2, 4, 5), "f")
        edges[0, :, 1] = 1
        left = expand(x, 3, -2, edges)
        self.assertTrue(left[:, :2].all())
        self.assertFalse(left[:, 2:].any())
        edges[0, 3, 1] = 0
        self.assertTrue(expand(x, 3, -2, edges).all())
        self.assertFalse(expand(x, 4, -2, edges).any())
        with self.assertRaises(ValueError):
            regions(x > 0, edges[:1])

    def test_seeds_and_containment_on_irregular_grids(self):
        rng = np.random.default_rng(7)
        for limit in [-3, 0, 1.3, 5]:
            x = rng.normal(size=(31, 37))
            edges = rng.normal(size=(2, *x.shape))
            out = masks(x, edges, limit)
            for mask in out.values():
                self.assertTrue(mask[x > limit].all())
            self.assertTrue((out["positive"] <= out["standard"]).all())
            self.assertTrue((out["tight"] <= out["bounded"]).all())
            self.assertTrue((out["bounded"] <= out["wide"]).all())
            np.testing.assert_array_equal(expand(x, limit, -2, edges * 0), out["wide"])

    def test_audit_rejects_non_nested_counts(self):
        results = {
            key: {"alerts": {"a": [5, 2, 3]}}
            for key in ("positive", "standard", "tight", "bounded", "wide")
        }
        check_growth(results)
        results["tight"]["alerts"]["a"] = [5, 1, 3]
        with self.assertRaises(ValueError):
            check_growth(results)
