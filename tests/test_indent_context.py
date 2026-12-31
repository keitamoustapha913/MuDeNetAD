import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import indent_context as ic
from normal_parts.indent_context_results import checked


class ContextTests(unittest.TestCase):
    def test_symmetry(self):
        patches = np.random.default_rng(42).integers(
            256, size=(3, 35, 35, 3), dtype="B"
        )
        torch.testing.assert_close(
            ic.describe(patches),
            ic.describe(np.rot90(patches, axes=(1, 2))),
            atol=0.0001,
            rtol=0.0001,
        )

    def test_regression_cannot_promote_negative_pixels(self):
        x = torch.zeros(3, 1)
        models = [(lambda x: x - 5, 0, 1)]
        out = ic.residual(models, x, np.array([-1, 0, 1]))
        np.testing.assert_equal(out, [0, 0, 6])

    def test_whole_photo_splits(self):
        x = torch.arange(10).repeat_interleave(3)
        seen = []

        def train(features, y):
            seen.append(features.unique().tolist())
            return features

        def residual(features, query, y):
            self.assertFalse(set(features.tolist()) & set(query.tolist()))
            return y

        with patch.object(ic, "train", train), patch.object(ic, "residual", residual):
            self.assertEqual(ic.review(x, np.arange(30), 3, 26), [29.0, 1])
        self.assertEqual([len(s) for s in seen], [8] * 5)
        with self.assertRaises(ValueError):
            ic.review(x, np.arange(30), 4, 0)

    def test_preserve_other_predictions(self):
        old = np.eye(2, dtype=bool)
        self.assertIs(ic.predict(None, old, [None]), old)

    def test_audit(self):
        record = {
            "proposals": [[4.0], {"a": [5, 1, 1]}],
            "strengths": {"a": 4.5},
            "healthy": 1,
            "audit": [
                {
                    "held": [4.0, 1],
                    "train": 3,
                    "validation": 2,
                    "sensitivity": [3, 4, 5],
                }
            ],
        }
        self.assertEqual(checked(record), record["proposals"])
        record["proposals"][0][0] = 3
        with self.assertRaises(ValueError):
            checked(record)
