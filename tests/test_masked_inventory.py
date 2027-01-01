import unittest

import numpy as np
import torch

from masked_inventory import (
    BLOCKS,
    SIDE,
    TYPES,
    Context,
    fields,
    inventory,
    logits_for_all,
    patches,
    train,
    unpack,
)
from masked_inventory_audit import summarize


class MaskedInventoryTests(unittest.TestCase):
    def test_hidden_region_cannot_influence_its_prediction(self):
        counts = torch.rand(3, BLOCKS, TYPES)
        model = Context(counts)
        changed = counts.clone()
        changed[:, 3] = 0
        a, b = [logits_for_all(model, x) for x in (counts, changed)]
        self.assertTrue(torch.equal(a[:, 3], b[:, 3]))
        self.assertFalse(torch.equal(a[:, 4], b[:, 4]))

    def test_spatial_order_and_spread(self):
        image = np.zeros((128, 128, 3), np.uint8)
        image[32:64, 64:96] = 255
        data = patches(image)
        self.assertEqual(float(data[6, :, :3].mean()), 1)
        self.assertEqual(float(data[:, :, 3:].max()), 0)
        occupied = unpack(data[..., 0])[0]
        self.assertEqual(int(occupied.sum()), 64)
        self.assertEqual(int(occupied[8:16, 16:24].sum()), 64)

    def test_scores_and_randomness(self):
        labels = torch.randint(TYPES, (3, BLOCKS, SIDE**2))
        counts = inventory(labels)
        original = torch.get_rng_state()
        model = train(counts, 31, steps=2)
        self.assertTrue(torch.equal(original, torch.get_rng_state()))
        scores = fields(model, labels)
        self.assertEqual(scores.shape, (3, 3, 32, 32))
        np.testing.assert_allclose(scores[:, 1] - scores[:, 0], scores[:, 2], atol=2e-6)

    def test_audit_counts_healthy_once(self):
        lines = ["p good/0 0", "p logical_anomalies/0 5", "p structural_anomalies/0 2"]
        groups = {
            "logical_anomalies": [1, 5, 4, 6, 1, 1, 1, 80, 1],
            "structural_anomalies": [1, 2, 0, 1, 0, 1, 1, 0, 0],
            "combined": [2, 7, 4, 6, 1, 1, 1, 40, 1],
        }
        rows = [
            [
                "p",
                42,
                1,
                1,
                [],
                [],
                dict.fromkeys(("site", "context", "difference"), groups),
            ]
        ]
        self.assertEqual(next(summarize(rows, lines))[3:], [61.538, 40, 1, 1, 1])
        groups["combined"][3] = 7
        with self.assertRaises(ValueError):
            list(summarize(rows, lines))
